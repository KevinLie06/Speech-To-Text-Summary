import threading
from typing import Callable

import numpy as np
from faster_whisper import WhisperModel

from app.config import settings


class FasterWhisperEngine:
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        language: str | None = settings.asr_language,
        cpu_threads: int | None = None,
        realtime_vad: bool | None = None,
    ) -> None:
        # Semua parameter opsional; default dari .env. Benchmark memakai override.
        self.model_name = model_name or settings.asr_model
        self.device = device or settings.asr_device
        self.compute_type = compute_type or settings.asr_compute_type
        self.language = language
        self.cpu_threads = cpu_threads or settings.asr_cpu_threads
        self.realtime_vad = settings.realtime_vad if realtime_vad is None else realtime_vad
        self.model: WhisperModel | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        if self.model is not None:
            return

        self.model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads if self.device == "cpu" else 0,
            num_workers=1,
        )

    def unload(self) -> None:
        with self._lock:
            self.model = None

    def transcribe_sync(
        self,
        audio: np.ndarray,
        realtime: bool = False,
        initial_prompt: str | None = None,
        on_progress: Callable[[float], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> dict:
        """on_progress(detik_audio_selesai) dipanggil per segmen; should_stop()
        menghentikan inference di antara segmen (untuk pembatalan job)."""
        if self.model is None:
            raise RuntimeError("Model ASR belum dimuat.")

        if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-4:
            return {"text": "", "language": self.language}

        options = {
            "language": self.language,
            "task": "transcribe",
            "beam_size": 1 if realtime else 3,
            "best_of": 1 if realtime else 3,
            "temperature": 0.0,
            "condition_on_previous_text": False if realtime else True,
            "vad_filter": self.realtime_vad if realtime else True,
            "without_timestamps": True,
        }
        if initial_prompt:
            options["initial_prompt"] = initial_prompt

        # faster-whisper returns a lazy generator. Iterating it performs inference.
        with self._lock:
            segments, info = self.model.transcribe(audio, **options)
            parts = []
            for segment in segments:
                parts.append(segment.text.strip())
                if on_progress:
                    on_progress(float(segment.end))
                if should_stop and should_stop():
                    break
            text = " ".join(parts).strip()

        return {
            "text": text,
            "language": getattr(info, "language", self.language),
        }


whisper_engine = FasterWhisperEngine()
