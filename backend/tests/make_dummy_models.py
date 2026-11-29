"""Build tiny stand-in model artifacts so the API can be tested without training.

These are NOT real models: they are trained on random data and only have the
right file names, formats and input/output shapes. Real models come from the
notebooks in /training.

Usage:
    python tests/make_dummy_models.py /some/output/dir
    AGRIPREDICT_MODEL_DIR=/some/output/dir uvicorn app.main:app --reload
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

REAL_CLASSES = Path(__file__).resolve().parents[1] / "MLmodels" / "models" / "disease_classes.json"

CROPS = ["rice", "maize", "cotton", "jute"]
YIELD_CROPS = ["Cotton(lint)", "Rice", "Sugarcane", "Wheat"]
YIELD_SEASONS = ["Kharif     ", "Rabi       ", "Summer     ", "Winter     ", "Whole Year "]
YIELD_STATES = ["Karnataka", "Maharashtra", "Punjab", "Uttar Pradesh"]


def _build_onnx(path: Path, n_classes: int, size: int | None):
    """Global-average-pool -> linear -> softmax. size=None makes H/W dynamic."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    hw = [size, size] if size else ["h", "w"]
    weights = np.random.RandomState(0).randn(3, n_classes).astype(np.float32) * 0.02
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["input"], ["pooled"], axes=[2, 3], keepdims=0),
            helper.make_node("MatMul", ["pooled", "w"], ["logits"]),
            helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
        ],
        "dummy_disease",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, *hw])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, ["N", n_classes])],
        initializer=[numpy_helper.from_array(weights, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def build(out_dir, disease_size: int | None = 64):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)

    # Crop recommendation: scaler + random forest + label encoder
    X = rng.rand(300, 7) * [140, 140, 200, 40, 100, 9, 300]
    names = np.array(CROPS)[rng.randint(0, len(CROPS), 300)]
    encoder = LabelEncoder().fit(CROPS)
    scaler = StandardScaler().fit(X)
    forest = RandomForestClassifier(n_estimators=20, random_state=0).fit(scaler.transform(X), encoder.transform(names))
    joblib.dump(forest, out / "rf_crop_model.pkl")
    joblib.dump(scaler, out / "crop_scaler.pkl")
    joblib.dump(encoder, out / "crop_label_encoder.pkl")

    # Yield: encoders dict + regressor, feature order = ml_service.YIELD_FEATURES
    encoders = {
        "Crop": LabelEncoder().fit(YIELD_CROPS),
        "Season": LabelEncoder().fit(YIELD_SEASONS),
        "State": LabelEncoder().fit(YIELD_STATES),
    }
    n = 400
    Xy = np.column_stack([
        rng.randint(0, len(YIELD_CROPS), n), rng.randint(0, len(YIELD_SEASONS), n),
        rng.randint(0, len(YIELD_STATES), n), rng.uniform(300, 2500, n),
        rng.uniform(20, 250, n), rng.uniform(0.1, 3, n),
    ])
    y = 0.5 + 0.002 * Xy[:, 3] + 0.01 * Xy[:, 4] + rng.rand(n) * 0.2
    joblib.dump(HistGradientBoostingRegressor(max_iter=30, random_state=0).fit(Xy, y), out / "yield_model.pkl")
    joblib.dump(encoders, out / "yield_encoders.pkl")

    # Disease: tiny ONNX + the real 38-class list
    classes = json.loads(REAL_CLASSES.read_text())
    shutil.copy(REAL_CLASSES, out / "disease_classes.json")
    _build_onnx(out / "disease_model.onnx", len(classes), disease_size)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print("Wrote dummy artifacts to", build(sys.argv[1]))
