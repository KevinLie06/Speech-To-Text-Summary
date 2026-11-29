import asyncio
import numpy as np
import torch
import whisper

from app.config import settings


class WhisperEngine:
    def __init__(self, model_name: str, language: str | None = None) -> None:
        self.model_name = model_name
        self.language = language
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model: whisper.Whisper | None = None
        self._lock = asyncio.Lock()

    def load(self) -> None:
        if self.model is None:
            self.model = whisper.load_model(self.model_name, device=self.device)

    def unload(self) -> None:
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _transcribe_sync(self, audio: np.ndarray) -> str:
        if self.model is None or audio.size == 0 or float(np.max(np.abs(audio))) < 1e-4:
            return ""
        options: dict = {"fp16": False}
        if self.language:
            options["language"] = self.language
        result = self.model.transcribe(audio, **options)
        return (result.get("text") or "").strip()

    async def transcribe(self, audio: np.ndarray) -> str:
        async with self._lock:
            return await asyncio.to_thread(self._transcribe_sync, audio)


whisper_engine = WhisperEngine(
    model_name=settings.whisper_model,
    language=settings.whisper_language,
)