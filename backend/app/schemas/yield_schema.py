from pydantic import BaseModel, Field
from typing import Optional


# ── Yield Input (stored in Supabase) ─────────────────
class YieldInputRequest(BaseModel):
    crop_name: str = Field(min_length=2, max_length=100)
    season: str = Field(min_length=2, max_length=50)
    area: float = Field(gt=0, le=1_000_000)
    fertilizer: float = Field(ge=0, le=10_000)
    pesticide: float = Field(ge=0, le=10_000)
    soil_type: str = Field(min_length=2, max_length=50)


class YieldInputResponse(BaseModel):
    id: str
    farmer_id: str
    crop_name: str
    season: str
    area: float
    fertilizer: float
    pesticide: float
    soil_type: str
    created_at: str


# ── Yield Prediction (from ML model) ─────────────────
class YieldPredictResponse(BaseModel):
    predicted_yield: float
    unit: str                   # quintals_per_acre


# ── Profit Estimation (from ML model) ────────────────
class ProfitResponse(BaseModel):
    estimated_profit_per_acre: float
    currency: str


# ── Crop Recommendation (from ML model) ──────────────
class CropRecommendRequest(BaseModel):
    nitrogen: float = Field(ge=0, le=10_000)
    phosphorus: float = Field(ge=0, le=10_000)
    potassium: float = Field(ge=0, le=10_000)
    temperature: float = Field(ge=-50, le=70)
    humidity: float = Field(ge=0, le=100)
    ph: float = Field(ge=0, le=14)
    rainfall: float = Field(ge=0, le=100_000)


class CropRecommendResponse(BaseModel):
    recommended_crop: str
    confidence: str


# ── Disease Detection (from ML model) ────────────────
class DiseaseResponse(BaseModel):
    disease: str
    confidence_percent: float
    treatment: Optional[dict] = None
