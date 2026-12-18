"""Pipeline transkripsi real-time.

Dipakai oleh endpoint WebSocket (/ws/realtime) DAN oleh benchmark real-time,
sehingga hasil evaluasi mengukur pipeline yang sama dengan yang dipakai user.

Alur:
- Audio masuk terus-menerus lewat add_audio().
- Setiap kali buffer mencapai `chunk_seconds`, potongan itu ditranskripsi
  sebagai hasil FINAL ("segment"), lalu jendela digeser sejauh
  chunk - overlap.
- Di antara dua hasil final, setiap `partial_seconds` audio baru, isi buffer
  yang belum lengkap ditranskripsi sebagai hasil SEMENTARA ("partial").
  Hasil sementara ini diganti oleh hasil final berikutnya di UI.
"""
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

TranscribeFn = Callable[[np.ndarray], dict]


@dataclass
class RealtimeEvent:
    type: str  # "partial" atau "segment" (final)
    text: str  # teks baru (sudah dibersihkan dari pengulangan overlap)
    language: str | None
    audio_start_sample: int  # posisi absolut dalam stream (sampel)
    audio_end_sample: int
    inference_seconds: float


def remove_repeated_overlap(previous: str, current: str, max_overlap: int = 12) -> str:
    """Remove repeated words caused by overlapping realtime audio windows."""
    previous_words = previous.split()
    current_words = current.split()

    max_size = min(len(previous_words), len(current_words), max_overlap)
    overlap = 0
    for size in range(max_size, 0, -1):
        left = [w.strip(".,!?;:()[]{}").lower() for w in previous_words[-size:]]
        right = [w.strip(".,!?;:()[]{}").lower() for w in current_words[:size]]
        if left == right:
            overlap = size
            break

    return " ".join(current_words[overlap:]).strip()


class RealtimeTranscriber:
    def __init__(
        self,
        transcribe: TranscribeFn,
        sample_rate: int,
        chunk_seconds: float,
        overlap_seconds: float,
        partial_seconds: float = 0.0,
        min_final_seconds: float = 0.2,
    ) -> None:
        self._transcribe = transcribe
        self.sample_rate = sample_rate
        self.chunk_samples = max(1, int(chunk_seconds * sample_rate))
        overlap = min(max(0, int(overlap_seconds * sample_rate)), self.chunk_samples - 1)
        self.step_samples = self.chunk_samples - overlap
        self.effective_overlap = overlap
        self.partial_samples = max(0, int(partial_seconds * sample_rate))
        self.min_final_samples = int(min_final_seconds * sample_rate)

        self.buffer = np.array([], dtype=np.float32)
        self.buffer_start = 0  # posisi absolut sampel buffer[0] dalam stream
        self.overlap_in_buffer = 0  # sampel di awal buffer yang sudah pernah difinalkan
        self.previous_text = ""  # teks final terakhir, untuk membuang overlap
        self.last_emit_end = 0  # posisi akhir audio pada hasil terakhir (final/partial)
        # Rata-rata bergerak (EMA) waktu inference, untuk memutuskan apakah CPU
        # masih sanggup menjalankan hasil sementara tanpa tertinggal.
        self.avg_inference_seconds: float | None = None
        self.partials_skipped = 0

    def partials_affordable(self) -> bool:
        """Partial hanya dijalankan bila beban per langkah (1 final + k partial)
        masih di bawah 80% durasi langkah. Whisper memproses jendela 30 detik
        per panggilan, jadi biaya per panggilan hampir tetap; di CPU lambat
        partial justru membuat server tertinggal dan latency membengkak."""
        if self.avg_inference_seconds is None:
            return True
        step_seconds = self.step_samples / self.sample_rate
        partials_per_step = step_seconds / (self.partial_samples / self.sample_rate)
        load = self.avg_inference_seconds * (1 + partials_per_step)
        return load <= 0.8 * step_seconds

    def add_audio(self, samples: np.ndarray) -> None:
        if samples.size:
            self.buffer = np.concatenate((self.buffer, samples.astype(np.float32, copy=False)))

    def _run(self, audio: np.ndarray, kind: str, start: int, end: int) -> RealtimeEvent:
        t0 = time.perf_counter()
        result = self._transcribe(audio)
        elapsed = time.perf_counter() - t0
        self.avg_inference_seconds = (
            elapsed if self.avg_inference_seconds is None
            else 0.7 * self.avg_inference_seconds + 0.3 * elapsed
        )

        text = (result.get("text") or "").strip()
        delta = remove_repeated_overlap(self.previous_text, text) if text else ""
        if kind == "segment" and text:
            self.previous_text = text

        return RealtimeEvent(
            type=kind,
            text=delta,
            language=result.get("language"),
            audio_start_sample=start,
            audio_end_sample=end,
            inference_seconds=elapsed,
        )

    def process(self) -> list[RealtimeEvent]:
        """Jalankan inference untuk audio yang sudah cukup. Event 'segment' selalu
        dikirim (meski teks kosong) agar UI tahu hasil sementara harus dihapus."""
        events: list[RealtimeEvent] = []

        while self.buffer.size >= self.chunk_samples:
            chunk = self.buffer[:self.chunk_samples].copy()
            start = self.buffer_start
            end = start + self.chunk_samples
            self.buffer = self.buffer[self.step_samples:].copy()
            self.buffer_start += self.step_samples
            self.overlap_in_buffer = self.effective_overlap
            events.append(self._run(chunk, "segment", start, end))
            self.last_emit_end = end

        if self.partial_samples and 0 < self.buffer.size < self.chunk_samples:
            buffer_end = self.buffer_start + self.buffer.size
            if buffer_end - self.last_emit_end >= self.partial_samples:
                if self.partials_affordable():
                    events.append(
                        self._run(self.buffer.copy(), "partial", self.buffer_start, buffer_end)
                    )
                else:
                    self.partials_skipped += 1
                self.last_emit_end = buffer_end

        return events

    def finish(self) -> list[RealtimeEvent]:
        """Finalkan sisa audio saat rekaman dihentikan (EOF)."""
        events: list[RealtimeEvent] = []
        fresh = self.buffer.size - self.overlap_in_buffer
        if fresh >= self.min_final_samples:
            start = self.buffer_start
            end = start + self.buffer.size
            events.append(self._run(self.buffer.copy(), "segment", start, end))
            self.last_emit_end = end

        self.buffer_start += self.buffer.size
        self.buffer = np.array([], dtype=np.float32)
        self.overlap_in_buffer = 0
        return events
