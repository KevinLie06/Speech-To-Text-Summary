import asyncio
import os
import tempfile
import time
from collections import deque
from pathlib import Path

from fastapi import APIRouter, File, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.audio_utils import (
    MediaDecodeError,
    media_file_to_float32_audio,
    pcm16_bytes_to_float32_audio,
)
from app.config import settings
from app.realtime import RealtimeEvent, RealtimeTranscriber
from app.summarizer import summarize_transcript
from app.whisper_engine import whisper_engine

router = APIRouter()

UPLOAD_READ_BYTES = 1024 * 1024  # baca upload per 1 MB, bukan sekaligus
# Sisa audio minimal (detik) agar potongan terakhir real-time layak ditranskripsi.
MIN_FINAL_CHUNK_SECONDS = 0.2


class UploadTooLarge(Exception):
    pass


async def _save_upload_to_tempfile(file: UploadFile, max_bytes: int) -> Path:
    """Salin upload ke file sementara per potongan agar RAM tidak membengkak."""
    suffix = Path(file.filename or "").suffix[:16]
    fd, tmp_name = tempfile.mkstemp(prefix="upload_", suffix=suffix)
    tmp_path = Path(tmp_name)
    total = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(UPLOAD_READ_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise UploadTooLarge()
                out.write(chunk)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


class SummarizeRequest(BaseModel):
    transcript: str = Field(min_length=1)
    max_sentences: int = Field(default=8, ge=1, le=30)


@router.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model": whisper_engine.model_name,
        "device": whisper_engine.device,
        "compute_type": whisper_engine.compute_type,
        "language": whisper_engine.language,
        "realtime": {
            "chunk_seconds": settings.realtime_chunk_seconds,
            "overlap_seconds": settings.realtime_overlap_seconds,
            "partial_seconds": settings.realtime_partial_seconds,
            "vad": whisper_engine.realtime_vad,
        },
    }


@router.post("/api/transcribe-file")
async def transcribe_file(request: Request, file: UploadFile = File(...)):
    max_bytes = settings.max_upload_mb * 1024 * 1024
    too_large = JSONResponse(
        {"error": f"File melebihi batas {settings.max_upload_mb} MB."},
        status_code=413,
    )

    # Jalur cepat: tolak lebih awal bila Content-Length sudah melewati batas.
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes + 1024 * 1024:
        return too_large

    tmp_path: Path | None = None
    try:
        try:
            tmp_path = await _save_upload_to_tempfile(file, max_bytes)
        except UploadTooLarge:
            return too_large

        audio = await asyncio.to_thread(
            media_file_to_float32_audio,
            tmp_path,
            settings.sample_rate,
        )
        if audio.size == 0:
            return JSONResponse(
                {"error": "Audio kosong atau format file tidak dapat dibaca."},
                status_code=400,
            )

        result = await asyncio.to_thread(
            whisper_engine.transcribe_sync,
            audio,
            False,
            None,
        )
        return {
            "filename": file.filename,
            "transcript": result["text"],
            "language": result["language"],
            "duration_seconds": round(audio.size / settings.sample_rate, 2),
        }
    except MediaDecodeError as exc:
        # Kesalahan dari sisi file (rusak / format tidak didukung), bukan server.
        return JSONResponse(
            {"error": f"File tidak dapat dibaca sebagai audio/video: {exc}"},
            status_code=400,
        )
    except Exception as exc:
        return JSONResponse(
            {"error": f"Gagal memproses file: {exc}"},
            status_code=500,
        )
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@router.post("/api/summarize")
async def summarize_endpoint(payload: SummarizeRequest):
    try:
        result = await asyncio.to_thread(
            summarize_transcript,
            payload.transcript,
            payload.max_sentences,
        )
        return result
    except Exception as exc:
        return JSONResponse(
            {"error": f"Gagal membuat ringkasan: {exc}"},
            status_code=500,
        )


@router.websocket("/ws/realtime")
async def websocket_realtime(websocket: WebSocket):
    await websocket.accept()

    session = RealtimeTranscriber(
        transcribe=lambda audio: whisper_engine.transcribe_sync(audio, True, None),
        sample_rate=settings.sample_rate,
        chunk_seconds=settings.realtime_chunk_seconds,
        overlap_seconds=settings.realtime_overlap_seconds,
        partial_seconds=settings.realtime_partial_seconds,
        min_final_seconds=MIN_FINAL_CHUNK_SECONDS,
    )
    # (posisi akhir sampel absolut, waktu tiba di server) per paket audio,
    # untuk menghitung latency server: kirim hasil - audio terakhirnya tiba.
    arrivals: deque[tuple[int, float]] = deque()
    received_samples = 0

    def arrival_time(sample_index: int) -> float:
        for end_sample, arrived_at in arrivals:
            if end_sample >= sample_index:
                return arrived_at
        return arrivals[-1][1] if arrivals else time.perf_counter()

    async def send_events(events: list[RealtimeEvent]) -> None:
        for event in events:
            sent_at = time.perf_counter()
            await websocket.send_json({
                "type": event.type,
                "text": event.text,
                "language": event.language,
                "audio_end_sample": event.audio_end_sample,
                "inference_ms": round(event.inference_seconds * 1000, 1),
                "server_latency_ms": round(
                    (sent_at - arrival_time(event.audio_end_sample)) * 1000, 1
                ),
            })
        # Buang catatan paket yang sudah tidak mungkin dirujuk lagi.
        while len(arrivals) > 1 and arrivals[0][0] < session.buffer_start:
            arrivals.popleft()

    try:
        await websocket.send_json({
            "type": "ready",
            "message": "Koneksi real-time siap.",
            "chunk_seconds": settings.realtime_chunk_seconds,
            "partial_seconds": settings.realtime_partial_seconds,
            "vad": whisper_engine.realtime_vad,
            "sample_rate": settings.sample_rate,
        })

        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes"):
                incoming = pcm16_bytes_to_float32_audio(message["bytes"])
                if incoming.size:
                    received_samples += incoming.size
                    arrivals.append((received_samples, time.perf_counter()))
                    session.add_audio(incoming)

                events = await asyncio.to_thread(session.process)
                await send_events(events)

            elif message.get("text") == "EOF":
                events = await asyncio.to_thread(session.finish)
                await send_events(events)
                await websocket.send_json({"type": "done"})
                break

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
