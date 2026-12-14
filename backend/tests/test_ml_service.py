import io
import re
import tempfile

import numpy as np
import pytest
from PIL import Image

import make_dummy_models
from MLmodels.models import ml_service


def _image_bytes(fmt="PNG", mode="RGB", size=(300, 200)):
    arr = np.random.RandomState(1).randint(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).convert(mode).save(buf, format=fmt)
    return buf.getvalue()


# ── crop recommendation ──
def test_predict_crop_shape_and_format():
    out = ml_service.predict_crop(N=90, P=42, K=43, temperature=21, humidity=82, ph=6.5, rainfall=203)
    assert set(out) == {"recommended_crop", "confidence"}
    assert out["recommended_crop"] in make_dummy_models.CROPS
    assert re.fullmatch(r"(High|Medium|Low) \(\d+%\)", out["confidence"])


# ── yield prediction ──
def test_predict_yield_accepts_exact_frontend_strings():
    # the React form sends padded season strings and 'Cotton(lint)'
    out = ml_service.predict_yield("Cotton(lint)", "Kharif     ", "Karnataka", 2, 900, 40, 1)
    assert out["unit"] == "quintals_per_acre"
    assert isinstance(out["predicted_yield"], float) and out["predicted_yield"] >= 0


def test_predict_yield_matches_case_and_multiword_state():
    a = ml_service.predict_yield("rice", "kharif", "uttar pradesh", 1, 1200, 50, 1)
    b = ml_service.predict_yield("Rice", "Kharif     ", "Uttar Pradesh", 1, 1200, 50, 1)
    assert a == b


def test_predict_yield_area_does_not_change_yield_per_acre():
    one = ml_service.predict_yield("Rice", "Rabi", "Punjab", 1, 800, 40, 1)
    many = ml_service.predict_yield("Rice", "Rabi", "Punjab", 250, 800, 40, 1)
    assert one == many


def test_predict_yield_unit_conversions(monkeypatch):
    seen = {}

    class Stub:
        def predict(self, X):
            seen["X"] = X
            return np.array([2.0])  # tonnes per hectare

    _, encoders = ml_service._yield_artifacts()
    monkeypatch.setattr(ml_service, "_yield_artifacts", lambda: (Stub(), encoders))
    out = ml_service.predict_yield("Rice", "Rabi", "Punjab", 5, 1000, 40.4686, 4.04686)
    assert out["predicted_yield"] == pytest.approx(2.0 * 4.04686, abs=0.01)   # 2 t/ha = 8.09 q/acre
    rainfall, fert_ha, pest_ha = seen["X"][0][3:]
    assert (rainfall, fert_ha, pest_ha) == (pytest.approx(1000), pytest.approx(100), pytest.approx(10))


def test_predict_yield_negative_output_is_clipped(monkeypatch):
    class Stub:
        def predict(self, X):
            return np.array([-1.5])

    _, encoders = ml_service._yield_artifacts()
    monkeypatch.setattr(ml_service, "_yield_artifacts", lambda: (Stub(), encoders))
    assert ml_service.predict_yield("Rice", "Rabi", "Punjab", 1, 1, 1, 1)["predicted_yield"] == 0


def test_unknown_crop_gives_clear_error():
    with pytest.raises(ValueError, match=r"Unknown crop 'Dragonfruit'.*Rice"):
        ml_service.predict_yield("Dragonfruit", "Rabi", "Punjab", 1, 800, 40, 1)


# ── disease detection ──
@pytest.mark.parametrize("fmt,mode", [("PNG", "RGB"), ("JPEG", "RGB"), ("PNG", "RGBA"), ("PNG", "L")])
def test_predict_disease_handles_common_image_types(fmt, mode):
    out = ml_service.predict_disease(_image_bytes(fmt, mode))
    assert set(out) == {"disease", "confidence_percent"}
    assert out["disease"] in ml_service._disease_artifacts()[1]
    assert 0 <= out["confidence_percent"] <= 100


def test_predict_disease_with_dynamic_input_size(tmp_path, monkeypatch):
    make_dummy_models.build(tmp_path, disease_size=None)   # H/W are symbolic in this ONNX
    monkeypatch.setattr(ml_service, "MODEL_DIR", str(tmp_path))
    ml_service._disease_artifacts.cache_clear()
    try:
        out = ml_service.predict_disease(_image_bytes())
        assert out["disease"] in ml_service._disease_artifacts()[1]
    finally:
        ml_service._disease_artifacts.cache_clear()


def test_predict_disease_rejects_non_image():
    with pytest.raises(Exception):
        ml_service.predict_disease(b"not an image")


# ── profit + robustness ──
def test_calculate_profit_uses_crop_economics():
    assert ml_service.calculate_profit(10, "Rice") == {"estimated_profit_per_acre": -5000, "currency": "INR"}
    assert ml_service.calculate_profit(10, "Rice", msp_price=3000)["estimated_profit_per_acre"] == 2000


def test_missing_model_file_is_a_clear_error_not_an_import_crash(monkeypatch):
    empty = tempfile.mkdtemp()
    monkeypatch.setattr(ml_service, "MODEL_DIR", empty)
    ml_service._crop_artifacts.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match="rf_crop_model.pkl.*training"):
            ml_service.predict_crop(1, 1, 1, 1, 1, 1, 1)
    finally:
        ml_service._crop_artifacts.cache_clear()


def test_gemini_failure_returns_error_dict_instead_of_raising(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no network")

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(ml_service.genai, "Client", boom)
    out = ml_service.get_disease_treatment("Tomato___Late_blight")
    assert "error" in out and "no network" in out["error"]
    assert ml_service.get_disease_treatment is ml_service.get_disease_treatment_advice
