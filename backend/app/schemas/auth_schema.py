from pydantic import BaseModel, Field


# ── Page 1: Basic Info ────────────────────────────────
class RegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    phone: str = Field(min_length=7, max_length=20)
    password: str = Field(min_length=8, max_length=128)
    state: str = Field(min_length=2, max_length=100)
    location: str = Field(min_length=2, max_length=200)
    land_area_acres: float = Field(gt=0, le=1_000_000)


# ── Page 2: Soil Health Card ──────────────────────────
class SoilUpdateRequest(BaseModel):
    nitrogen: float = Field(ge=0, le=10_000)
    phosphorus: float = Field(ge=0, le=10_000)
    potassium: float = Field(ge=0, le=10_000)
    ph: float = Field(ge=0, le=14)


# ── Login ─────────────────────────────────────────────
class LoginRequest(BaseModel):
    phone: str = Field(min_length=7, max_length=20)
    password: str = Field(min_length=1, max_length=128)


# ── Responses ─────────────────────────────────────────
class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    farmer_id: str
    name: str


class MessageResponse(BaseModel):
    message: str


class ProfileResponse(BaseModel):
    id: str
    name: str
    phone: str
    state: str
    location: str
    land_area_acres: float
    nitrogen: float | None = None
    phosphorus: float | None = None
    potassium: float | None = None
    ph: float | None = None
