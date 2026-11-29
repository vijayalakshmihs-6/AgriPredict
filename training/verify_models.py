"""Check a folder of trained models before you deploy them.

    python training/verify_models.py backend/MLmodels/models [optional_leaf_photo.jpg]

Loads the files through the SAME code the API uses (ml_service.py) and runs a prediction
for each feature. Exits with code 1 if anything is missing, mismatched or implausible.
"""
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
models_dir = Path(sys.argv[1] if len(sys.argv) > 1 else REPO / "backend" / "MLmodels" / "models").resolve()
photo = Path(sys.argv[2]) if len(sys.argv) > 2 else None

import os  # noqa: E402

os.environ["AGRIPREDICT_MODEL_DIR"] = str(models_dir)
sys.path.insert(0, str(REPO / "backend"))

failures = []


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        failures.append(name)


print(f"Checking {models_dir}\n")
required = ["rf_crop_model.pkl", "crop_scaler.pkl", "crop_label_encoder.pkl", "yield_model.pkl",
            "yield_encoders.pkl", "disease_model.onnx", "disease_classes.json"]
for f in required:
    p = models_dir / f
    check(f"file {f}", p.exists() and p.stat().st_size > 0, f"{p.stat().st_size/1e6:.2f} MB" if p.exists() else "missing")
if failures:
    sys.exit("\nMissing files, copy the notebook outputs into the folder first.")

import sklearn  # noqa: E402

pinned = next((l.split("==")[1].strip() for l in (REPO / "backend" / "requirements.txt").read_text().splitlines()
               if l.startswith("scikit-learn==")), None)
check("scikit-learn matches backend/requirements.txt", sklearn.__version__ == pinned, f"{sklearn.__version__} vs {pinned}")

from MLmodels.models import ml_service as ml  # noqa: E402

print("\nCrop recommendation")
try:
    r = ml.predict_crop(N=90, P=42, K=43, temperature=20.9, humidity=82, ph=6.5, rainfall=202.9)
    print("   rice-like field ->", r)
    check("returns a crop and a confidence", bool(r["recommended_crop"]) and "%" in r["confidence"])
except Exception as e:
    check("predict_crop runs", False, repr(e))

print("\nYield prediction (the combinations the app's form offers)")
cases = [("Rice", "Kharif     ", "Punjab", 1000, 100, 1.5), ("Wheat", "Rabi       ", "Punjab", 600, 120, 1.0),
         ("Sugarcane", "Whole Year ", "Maharashtra", 1200, 150, 2.0), ("Cotton(lint)", "Kharif     ", "Gujarat", 800, 60, 2.0)]
for crop, season, state, rain, fert, pest in cases:
    try:
        r = ml.predict_yield(crop, season, state, 2, rain, fert, pest)
        print(f"   {crop:13s} {season.strip():10s} {state:12s} -> {r['predicted_yield']:8.2f} {r['unit']}")
        check(f"{crop} yield is plausible (0 to 1000 q/acre)", 0 < r["predicted_yield"] < 1000)
    except Exception as e:
        check(f"{crop} yield runs", False, repr(e))

print("\nDisease detection")
try:
    session, classes = ml._disease_artifacts()
    n_out = session.get_outputs()[0].shape[1]
    check("class list length equals model outputs", n_out == len(classes), f"{len(classes)} classes vs {n_out} outputs")
    print("   input:", session.get_inputs()[0].shape, "| first classes:", classes[:3])
    if photo:
        data = photo.read_bytes()
    else:
        import numpy as np
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(np.random.RandomState(0).randint(0, 255, (256, 256, 3), dtype=np.uint8)).save(buf, "JPEG")
        data = buf.getvalue()
        print("   (no photo given: using random noise, so the answer itself is meaningless)")
    r = ml.predict_disease(data)
    print("   ->", r)
    check("returns a known class and a valid percentage", r["disease"] in classes and 0 <= r["confidence_percent"] <= 100)
except Exception as e:
    check("predict_disease runs", False, repr(e))

print()
if failures:
    sys.exit(f"{len(failures)} check(s) failed: {failures}")
print("All checks passed.")
