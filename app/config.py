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

    # Default dipilih lewat benchmark_realtime di CPU 4-core (Ryzen 3 5300U):
    # chunk 4 s + partial 1.5 s menjaga RTF < 1 (server tidak tertinggal).
    realtime_chunk_seconds: float = float(os.getenv("REALTIME_CHUNK_SECONDS", "4.0"))
    realtime_overlap_seconds: float = float(os.getenv("REALTIME_OVERLAP_SECONDS", "0.4"))
    # Interval hasil sementara (partial). 0 = nonaktif (hanya hasil final per potongan).
    realtime_partial_seconds: float = float(os.getenv("REALTIME_PARTIAL_SECONDS", "1.5"))
    # Silero VAD (bawaan faster-whisper) di jalur real-time untuk menekan halusinasi saat hening.
    realtime_vad: bool = _env_bool("REALTIME_VAD", True)

    # Two-pass: setelah rekaman live selesai, seluruh audionya ditranskripsi ulang
    # dengan model yang lebih akurat (mode file: beam 3, VAD, konteks penuh).
    refine_enabled: bool = _env_bool("REFINE_ENABLED", True)
    refine_auto: bool = _env_bool("REFINE_AUTO", True)  # mulai otomatis setelah Stop
    refine_model: str = os.getenv("REFINE_MODEL", "small")
    # Daftar model yang boleh dipilih user (mencegah unduhan model sembarangan).
    refine_models: tuple[str, ...] = tuple(
        m.strip() for m in os.getenv("REFINE_MODELS", "small,large-v3-turbo").split(",") if m.strip()
    )
    refine_max_recordings: int = int(os.getenv("REFINE_MAX_RECORDINGS", "5"))

    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "500"))

    # Penyedia ringkasan: auto | gemini | openai | extractive.
    # auto = Gemini bila GEMINI_API_KEY ada, lalu OpenAI, lalu ekstraktif lokal.
    summary_provider: str = os.getenv("SUMMARY_PROVIDER", "auto").strip().lower()

    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or None
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    # Batas waktu per panggilan; model yang sedang ramai bisa menggantung lama.
    summary_timeout_seconds: float = float(os.getenv("SUMMARY_TIMEOUT_SECONDS", "120"))
    gemini_base_url: str = os.getenv(
        "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    # Tingkat "thinking" Gemini (lihat dokumentasi OpenAI compatibility): none|minimal|low|medium|high.
    # Kosongkan untuk default model. "none" hanya didukung model 2.5.
    gemini_reasoning_effort: str | None = os.getenv("GEMINI_REASONING_EFFORT", "low").strip() or None

    openai_api_key: str | None = os.getenv("OPENAI_API_KEY") or None
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    summary_max_chars_per_chunk: int = int(os.getenv("SUMMARY_MAX_CHARS_PER_CHUNK", "14000"))
    summary_max_chunks: int = int(os.getenv("SUMMARY_MAX_CHUNKS", "12"))


settings = Settings()
