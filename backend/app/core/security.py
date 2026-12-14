from datetime import datetime, timedelta, timezone
from jose import jwt, JWTError
from passlib.context import CryptContext
from fastapi import HTTPException
from app.core.config import settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def create_token(farmer_id: str) -> str:
    payload = {
        "sub": farmer_id,
        "exp": datetime.now(timezone.utc) + timedelta(hours=settings.jwt_expire_hours)
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def decode_token(token: str) -> str:
    """Returns farmer_id or raises 401."""
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
        return payload.get("sub")
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token.")


def get_farmer_id(authorization: str) -> str:
    """Extract farmer_id from 'Bearer <token>' header."""
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip() or " " in token.strip():
        raise HTTPException(status_code=401, detail="Bearer token required.")
    farmer_id = decode_token(token.strip())
    if not farmer_id:
        raise HTTPException(status_code=401, detail="Invalid token subject.")
    return farmer_id
