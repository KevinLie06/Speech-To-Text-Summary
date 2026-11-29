import threading
import numpy as np
from faster_whisper import WhisperModel

from app.config import settings


class FasterWhisperEngine:
    def __init__(self) -> None:
        self.model_name = settings.asr_model
        self.device = settings.asr_device
        self.compute_type = settings.asr_compute_type
        self.language = settings.asr_language
        self.model: WhisperModel | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        if self.model is not None:
            return

        self.model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=settings.asr_cpu_threads if self.device == "cpu" else 0,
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
    ) -> dict:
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
            "vad_filter": False if realtime else True,
            "without_timestamps": True,
        }
        if initial_prompt:
            options["initial_prompt"] = initial_prompt

        # faster-whisper returns a lazy generator. Iterating it performs inference.
        with self._lock:
            segments, info = self.model.transcribe(audio, **options)
            text = " ".join(segment.text.strip() for segment in segments).strip()

        return {
            "text": text,
            "language": getattr(info, "language", self.language),
        }


whisper_engine = FasterWhisperEngine()
