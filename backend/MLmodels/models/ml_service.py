"""ML service for AgriPredict AI (no TensorFlow).

Public functions keep the same names, signatures and response shapes as the
original service, so the API routes and the React frontend are unchanged:

    predict_crop, predict_disease, predict_yield, calculate_profit,
    get_disease_treatment (alias of get_disease_treatment_advice)

Model artifacts (all in MODEL_DIR, produced by the notebooks in /training):

    rf_crop_model.pkl        scikit-learn RandomForestClassifier (crop recommendation)
    crop_scaler.pkl          scikit-learn StandardScaler for the 7 soil/weather inputs
    crop_label_encoder.pkl   scikit-learn LabelEncoder (class index -> crop name)
    yield_model.pkl          scikit-learn regressor, predicts yield in TONNES PER HECTARE
    yield_encoders.pkl       dict {"Crop": LabelEncoder, "Season": ..., "State": ...}
    disease_model.onnx       image classifier (PlantVillage, 38 classes), softmax output,
                             input float32 NCHW in 0-255 range (normalisation is baked in)
    disease_classes.json     list of class names, index-aligned with the ONNX output

Models are loaded lazily on first use, so a missing file only breaks the one
feature that needs it instead of crashing the whole API at import time.
Set AGRIPREDICT_MODEL_DIR to load the artifacts from somewhere else.
"""
import io
import json
import os
from functools import lru_cache

import joblib
import numpy as np
from dotenv import load_dotenv
from PIL import Image

from google import genai

load_dotenv()
MODEL_DIR = os.environ.get("AGRIPREDICT_MODEL_DIR") or os.path.dirname(os.path.abspath(__file__))

# Order of the 7 crop-recommendation inputs. The training notebook uses the same order.
CROP_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
# Order of the yield-model inputs. The training notebook uses the same order.
YIELD_FEATURES = ["Crop", "Season", "State", "Annual_Rainfall", "Fertilizer_per_ha", "Pesticide_per_ha"]

ACRE_IN_HA = 0.404686                      # 1 acre = 0.404686 hectare
TONNE_PER_HA_TO_QUINTAL_PER_ACRE = 10 * ACRE_IN_HA   # 1 t/ha = 10 q/ha = 4.04686 q/acre
DEFAULT_IMAGE_SIZE = 224


# ── Loading helpers ───────────────────────────────────────────────────────────
def _path(name: str) -> str:
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file '{name}' not found in {MODEL_DIR}. "
            "Train it with the notebooks in /training and copy it there."
        )
    return path


@lru_cache(maxsize=None)
def _crop_artifacts():
    return (
        joblib.load(_path("rf_crop_model.pkl")),
        joblib.load(_path("crop_scaler.pkl")),
        joblib.load(_path("crop_label_encoder.pkl")),
    )


@lru_cache(maxsize=None)
def _yield_artifacts():
    return joblib.load(_path("yield_model.pkl")), joblib.load(_path("yield_encoders.pkl"))


@lru_cache(maxsize=None)
def _disease_artifacts():
    import onnxruntime as ort  # imported here so the rest of the API works without it

    session = ort.InferenceSession(_path("disease_model.onnx"), providers=["CPUExecutionProvider"])
    with open(_path("disease_classes.json"), "r") as f:
        classes = json.load(f)
    return session, classes


def _encode(encoder, value: str, what: str) -> int:
    """Encode a category, ignoring case and surrounding spaces.

    The dataset stores values like 'Kharif     ' (padded) and 'Uttar Pradesh'
    (two words), so a plain .capitalize() or exact match is not safe.
    """
    wanted = str(value).strip().lower()
    for idx, cls in enumerate(encoder.classes_):
        if str(cls).strip().lower() == wanted:
            return int(encoder.transform([cls])[0])
    known = ", ".join(sorted(str(c).strip() for c in encoder.classes_))
    raise ValueError(f"Unknown {what} '{str(value).strip()}'. Known values: {known}")


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


# ── Feature 2: Crop Recommendation ────────────────────────────────────────────
def predict_crop(N: float, P: float, K: float, temperature: float, humidity: float, ph: float, rainfall: float):
    """Feature 2: Crop Recommendation"""
    model, scaler, encoder = _crop_artifacts()
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]], dtype=float)
    proba = model.predict_proba(scaler.transform(input_data))[0]
    best = int(np.argmax(proba))
    crop_name = encoder.inverse_transform([model.classes_[best]])[0]
    pct = float(proba[best]) * 100
    level = "High" if pct >= 80 else "Medium" if pct >= 50 else "Low"
    return {"recommended_crop": str(crop_name), "confidence": f"{level} ({pct:.0f}%)"}


# ── Feature 1: Disease Detection ──────────────────────────────────────────────
def predict_disease(image_bytes: bytes):
    """Feature 1: Disease Detection"""
    session, classes = _disease_artifacts()
    inp = session.get_inputs()[0]
    height, width = (d if isinstance(d, int) else DEFAULT_IMAGE_SIZE for d in inp.shape[2:4])

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((width, height))
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[np.newaxis, ...]  # NCHW, 0-255

    out = np.asarray(session.run(None, {inp.name: arr})[0])[0].astype(np.float64)
    probs = out if (out.min() >= 0 and abs(out.sum() - 1.0) < 1e-3) else _softmax(out)

    class_idx = int(np.argmax(probs))
    return {
        "disease": classes[class_idx],
        "confidence_percent": round(float(probs[class_idx]) * 100, 2),
    }


# ── Feature 3: Yield Prediction ───────────────────────────────────────────────
def predict_yield(crop: str, season: str, state: str, area: float,
                  annual_rainfall: float, fertilizer: float, pesticide: float):
    """Feature 3: Yield Prediction

    Inputs follow the API: area in acres, fertilizer and pesticide in kg/acre.
    The model works per hectare (that is how the training data is normalised),
    so these are converted here, and its t/ha output is converted to quintals/acre.
    `area` is accepted for API compatibility but does not change the yield:
    yield per unit area does not depend on the size of the plot.
    """
    model, encoders = _yield_artifacts()
    features = [[
        _encode(encoders["Crop"], crop, "crop"),
        _encode(encoders["Season"], season, "season"),
        _encode(encoders["State"], state, "state"),
        float(annual_rainfall),
        float(fertilizer) / ACRE_IN_HA,   # kg/acre -> kg/ha
        float(pesticide) / ACRE_IN_HA,    # kg/acre -> kg/ha
    ]]
    tonnes_per_ha = max(float(model.predict(np.array(features, dtype=float))[0]), 0.0)
    return {
        "predicted_yield": round(tonnes_per_ha * TONNE_PER_HA_TO_QUINTAL_PER_ACRE, 2),
        "unit": "quintals_per_acre",
    }


# ── Feature 4: Profit Estimation ──────────────────────────────────────────────
_CROP_ECONOMICS = {
    "rice": {"msp": 2300, "cost": 28_000},
    "wheat": {"msp": 2275, "cost": 22_000},
    "cotton(lint)": {"msp": 7_121, "cost": 32_000},
    "sugarcane": {"msp": 340, "cost": 38_000},
}


def calculate_profit(predicted_yield: float, crop: str, msp_price: float | None = None):
    """Estimate per-acre profit using crop-specific MSP and production costs."""
    economics = _CROP_ECONOMICS.get(str(crop).strip().lower(), {"msp": 2300, "cost": 25_000})
    price = economics["msp"] if msp_price is None else msp_price
    revenue = predicted_yield * price
    estimated_cost = economics["cost"]
    profit = revenue - estimated_cost
    return {"estimated_profit_per_acre": round(profit, 2), "currency": "INR"}


# ── Treatment advice (Gemini) ─────────────────────────────────────────────────
def get_disease_treatment_advice(disease_name: str):
    """Pesticide and Fertilizer using Gemini model"""
    try:
        prompt = f"""
        An agricultural AI has just diagnosed a crop with the following disease: {disease_name}.
        Provide actionable, simple advice for a farmer to treat this issue.

        You MUST return the response strictly in the following JSON format, with no markdown formatting or extra text:
        {{
            "disease_name": "{disease_name}",
            "danger_level": "Low, Medium, or High",
            "organic_treatment": "One natural or organic way to treat or manage this disease.",
            "chemical_pesticide": "Name one standard chemical pesticide used for this (keep it brief).",
            "prevention_tip": "One short tip on how to prevent this from happening next season."
        }}
        """

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not configured")
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )

        response_text = response.text
        if not response_text:
            raise ValueError("Empty response from Gemini API")

        return json.loads(response_text)

    except Exception as e:
        return {"error": f"Failed to generate treatment advice: {str(e)}"}


get_disease_treatment = get_disease_treatment_advice
