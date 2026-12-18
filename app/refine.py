"""Two-pass transcription.

Pass 1 (live): model ringan (ASR_MODEL, mis. base) menghasilkan teks real-time.
Pass 2 (refine): setelah rekaman selesai, seluruh audio sesi ditranskripsi ulang
dengan model yang lebih akurat (REFINE_MODEL, mis. small) dalam mode file:
beam 3, VAD, dan konteks penuh (tidak dipotong per jendela 4 detik).

Audio sesi live ditulis ke file PCM16 sementara selama rekaman. Job refine
berjalan satu per satu di thread terpisah agar tidak memblokir server.
"""
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.config import settings
from app.whisper_engine import FasterWhisperEngine


@dataclass
class Recording:
    id: str
    path: Path
    samples: int

    @property
    def seconds(self) -> float:
        return self.samples / settings.sample_rate


@dataclass
class RefineJob:
    id: str
    recording_id: str
    model: str
    audio_seconds: float
    status: str = "queued"  # queued | loading_model | transcribing | done | error | cancelled
    processed_seconds: float = 0.0
    text: str = ""
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cancel_requested: bool = False

    def to_dict(self) -> dict:
        elapsed = None
        if self.started_at:
            elapsed = (self.finished_at or time.time()) - self.started_at
        progress = 1.0 if self.status == "done" else (
            min(1.0, self.processed_seconds / self.audio_seconds) if self.audio_seconds else 0.0
        )
        return {
            "job_id": self.id,
            "recording_id": self.recording_id,
            "model": self.model,
            "status": self.status,
            "progress": round(progress, 3),
            "audio_seconds": round(self.audio_seconds, 2),
            "elapsed_seconds": None if elapsed is None else round(elapsed, 2),
            "rtf": None if (self.status != "done" or not self.audio_seconds or elapsed is None)
            else round(elapsed / self.audio_seconds, 3),
            "text": self.text if self.status == "done" else "",
            "error": self.error,
        }


class SessionRecorder:
    """Menulis audio PCM16 sesi live ke file sementara."""

    def __init__(self, directory: Path) -> None:
        fd, name = tempfile.mkstemp(prefix="live_", suffix=".pcm", dir=directory)
        self.path = Path(name)
        self._file = os.fdopen(fd, "wb")
        self.samples = 0

    def write(self, pcm16: bytes) -> None:
        usable = len(pcm16) - (len(pcm16) % 2)
        if usable:
            self._file.write(pcm16[:usable])
            self.samples += usable // 2

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def discard(self) -> None:
        self.close()
        self.path.unlink(missing_ok=True)


class RefineManager:
    def __init__(self) -> None:
        self.directory = Path(tempfile.mkdtemp(prefix="lecture_refine_"))
        self._recordings: "OrderedDict[str, Recording]" = OrderedDict()
        self._jobs: dict[str, RefineJob] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="refine")
        self._engine: FasterWhisperEngine | None = None  # hanya satu model refine di RAM
        # Satu pekerjaan model akurat pada satu waktu (job refine maupun upload file),
        # supaya pergantian model tidak terjadi saat model sedang dipakai.
        self._run_lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return settings.refine_enabled and bool(settings.refine_models)

    def info(self) -> dict:
        return {
            "enabled": self.enabled,
            "auto": settings.refine_auto,
            "default_model": settings.refine_model,
            "models": list(settings.refine_models),
        }

    def new_recorder(self) -> SessionRecorder | None:
        return SessionRecorder(self.directory) if self.enabled else None

    def register(self, recorder: SessionRecorder) -> Recording | None:
        recorder.close()
        if recorder.samples == 0:
            recorder.discard()
            return None
        recording = Recording(id=uuid.uuid4().hex, path=recorder.path, samples=recorder.samples)
        with self._lock:
            self._recordings[recording.id] = recording
            self._prune_locked()
        return recording

    def _prune_locked(self) -> None:
        busy = {j.recording_id for j in self._jobs.values() if j.status in ("queued", "loading_model", "transcribing")}
        while len(self._recordings) > max(1, settings.refine_max_recordings):
            oldest_id = next((rid for rid in self._recordings if rid not in busy), None)
            if oldest_id is None:
                break
            self._recordings.pop(oldest_id).path.unlink(missing_ok=True)

    def start(self, recording_id: str, model: str) -> RefineJob:
        if model not in settings.refine_models:
            raise ValueError(f"Model '{model}' tidak diizinkan. Pilihan: {', '.join(settings.refine_models)}.")
        with self._lock:
            recording = self._recordings.get(recording_id)
            if recording is None:
                raise KeyError("Rekaman tidak ditemukan atau sudah dihapus.")
            job = RefineJob(id=uuid.uuid4().hex, recording_id=recording_id,
                            model=model, audio_seconds=recording.seconds)
            self._jobs[job.id] = job
        self._executor.submit(self._run, job, recording)
        return job

    def get(self, job_id: str) -> RefineJob | None:
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> RefineJob | None:
        job = self._jobs.get(job_id)
        if job and job.status in ("queued", "loading_model", "transcribing"):
            job.cancel_requested = True
        return job

    def _engine_for(self, model: str) -> FasterWhisperEngine:
        if self._engine is None or self._engine.model_name != model:
            if self._engine is not None:
                self._engine.unload()
            # Instance terpisah dari engine live supaya lock-nya tidak saling memblokir.
            self._engine = FasterWhisperEngine(model_name=model)
            self._engine.load()
        return self._engine

    def transcribe_audio(self, audio: np.ndarray, model: str) -> dict:
        """Transkripsi mode file dengan model akurat (dipakai upload file)."""
        if model not in settings.refine_models:
            raise ValueError(f"Model '{model}' tidak diizinkan. Pilihan: {', '.join(settings.refine_models)}.")
        with self._run_lock:
            return self._engine_for(model).transcribe_sync(audio, False, None)

    def _run(self, job: RefineJob, recording: Recording) -> None:
        with self._run_lock:
            self._run_locked(job, recording)

    def _run_locked(self, job: RefineJob, recording: Recording) -> None:
        job.started_at = time.time()
        try:
            if job.cancel_requested:
                job.status = "cancelled"
                return
            job.status = "loading_model"
            engine = self._engine_for(job.model)
            if job.cancel_requested:
                job.status = "cancelled"
                return

            job.status = "transcribing"
            pcm = np.fromfile(recording.path, dtype="<i2")
            audio = pcm.astype(np.float32) / 32768.0

            def progress(seconds: float) -> None:
                job.processed_seconds = seconds

            result = engine.transcribe_sync(
                audio, False, None,
                on_progress=progress,
                should_stop=lambda: job.cancel_requested,
            )
            if job.cancel_requested:
                job.status = "cancelled"
                return
            job.text = result["text"]
            job.status = "done"
        except Exception as exc:  # dilaporkan ke UI lewat status job
            job.status = "error"
            job.error = str(exc)
        finally:
            job.finished_at = time.time()

    def shutdown(self) -> None:
        for job in self._jobs.values():
            job.cancel_requested = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self._engine is not None:
            self._engine.unload()
        shutil.rmtree(self.directory, ignore_errors=True)


refine_manager = RefineManager()
