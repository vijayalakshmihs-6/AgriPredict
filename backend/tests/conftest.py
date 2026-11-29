"""Test setup: build stand-in models and fake credentials BEFORE the app is imported."""
import os
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))          # so `app` and `MLmodels` import like they do under uvicorn
sys.path.insert(0, str(BACKEND / "tests"))

import make_dummy_models  # noqa: E402

MODEL_DIR = tempfile.mkdtemp(prefix="agripredict_models_")
make_dummy_models.build(MODEL_DIR, disease_size=64)

os.environ["AGRIPREDICT_MODEL_DIR"] = MODEL_DIR
os.environ.setdefault("SUPABASE_URL", "https://dummy-project.supabase.co")
os.environ.setdefault("SUPABASE_KEY", "eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoiYW5vbiJ9.c2lnbmF0dXJl")  # fake, JWT-shaped
os.environ.setdefault("GEMINI_API_KEY", "dummy")
