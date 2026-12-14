import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).parent.parent.parent / ".env")

class Settings:
    supabase_url: str = os.getenv("SUPABASE_URL", "")
    supabase_key: str = os.getenv("SUPABASE_KEY", "")
    jwt_secret: str = os.getenv("JWT_SECRET", "")
    jwt_expire_hours: int = 24
    openweather_api_key: str = os.getenv("OPENWEATHER_API_KEY", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")

    def __init__(self) -> None:
        if not self.jwt_secret:
            raise RuntimeError("JWT_SECRET must be set; refusing to start with an insecure default.")
        if not self.supabase_url or not self.supabase_key:
            raise RuntimeError("SUPABASE_URL and SUPABASE_KEY must be set.")

settings = Settings()
