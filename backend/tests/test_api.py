"""End-to-end through the real FastAPI routes (Supabase and Gemini are faked)."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.security import create_token
from app.main import app
import app.api.routes.recommend as routes

client = TestClient(app)
AUTH = {"Authorization": f"Bearer {create_token('farmer-1')}"}


class FakeSupabase:
    """Minimal stand-in for supabase.table(...).select().eq().order().limit().execute()."""

    def __init__(self, tables):
        self.tables, self.current = tables, None

    def table(self, name):
        self.current = name
        return self

    def __getattr__(self, _):          # select / eq / order / limit / insert -> chainable
        return lambda *a, **k: self

    def execute(self):
        return type("R", (), {"data": self.tables[self.current]})()


def _png():
    buf = io.BytesIO()
    Image.fromarray(np.random.RandomState(2).randint(0, 255, (120, 90, 3), dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_health():
    assert client.get("/health").status_code == 200


def test_recommend_crop_requires_valid_token():
    body = dict(nitrogen=90, phosphorus=42, potassium=43, temperature=21, humidity=82, ph=6.5, rainfall=203)
    assert client.post("/recommend-crop", json=body).status_code == 422          # header missing
    assert client.post("/recommend-crop", json=body, headers={"Authorization": "Bearer nope"}).status_code == 401
    r = client.post("/recommend-crop", json=body, headers=AUTH)
    assert r.status_code == 200
    assert set(r.json()) == {"recommended_crop", "confidence"}


def test_detect_disease_returns_prediction_plus_treatment(monkeypatch):
    advice = {"disease_name": "x", "danger_level": "High", "organic_treatment": "o",
              "chemical_pesticide": "c", "prevention_tip": "p"}
    monkeypatch.setattr(routes, "get_disease_treatment", lambda name: advice)
    r = client.post("/detect-disease", files={"file": ("leaf.png", _png(), "image/png")}, headers=AUTH)
    assert r.status_code == 200, r.text
    body = r.json()
    assert {"disease", "confidence_percent", "treatment"} <= set(body)
    assert body["treatment"] == advice


def test_yield_input_get_runs_model_and_profit(monkeypatch):
    fake = FakeSupabase({
        "farmers": [{"id": "farmer-1", "state": "Karnataka", "rainfall": 900}],
        "yield_inputs": [{"crop_name": "Cotton(lint)", "season": "Kharif     ", "area": 2.0,
                          "fertilizer": 40.0, "pesticide": 1.0, "soil_type": "Loamy"}],
    })
    monkeypatch.setattr(routes, "supabase", fake)
    r = client.get("/yield-input", headers=AUTH)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"]["unit"] == "quintals_per_acre"
    assert body["profit"]["currency"] == "INR"
    expected = round(body["prediction"]["predicted_yield"] * 7121 - 32000, 2)
    assert body["profit"]["estimated_profit_per_acre"] == pytest.approx(expected)


def test_predict_profit_endpoint():
    r = client.post("/predict-profit?predicted_yield=10&crop=Rice", headers=AUTH)
    assert r.status_code == 200
    assert r.json() == {"estimated_profit_per_acre": -5000.0, "currency": "INR"}
