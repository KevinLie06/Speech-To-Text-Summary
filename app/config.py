import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    asr_model: str = os.getenv("ASR_MODEL", "base")
    asr_device: str = os.getenv("ASR_DEVICE", "cpu")
    asr_compute_type: str = os.getenv("ASR_COMPUTE_TYPE", "int8")
    asr_language: str | None = os.getenv("ASR_LANGUAGE", "id") or None
    asr_cpu_threads: int = int(os.getenv("ASR_CPU_THREADS", "4"))
    sample_rate: int = int(os.getenv("SAMPLE_RATE", "16000"))

    realtime_chunk_seconds: float = float(os.getenv("REALTIME_CHUNK_SECONDS", "2.5"))
    realtime_overlap_seconds: float = float(os.getenv("REALTIME_OVERLAP_SECONDS", "0.4"))

    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "500"))

    openai_api_key: str | None = os.getenv("OPENAI_API_KEY") or None
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    summary_max_chars_per_chunk: int = int(os.getenv("SUMMARY_MAX_CHARS_PER_CHUNK", "14000"))
    summary_max_chunks: int = int(os.getenv("SUMMARY_MAX_CHUNKS", "12"))


settings = Settings()
