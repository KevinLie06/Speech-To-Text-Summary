import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    whisper_model: str = os.getenv("WHISPER_MODEL", "base")
    whisper_language: str | None = os.getenv("WHISPER_LANGUAGE") or None
    sample_rate: int = int(os.getenv("SAMPLE_RATE", "16000"))
    realtime_buffer_seconds: float = float(os.getenv("REALTIME_BUFFER_SECONDS", "3.5"))


settings = Settings()