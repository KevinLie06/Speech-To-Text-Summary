import asyncio
from fastapi import APIRouter, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import numpy as np

from app.audio_utils import (
    media_bytes_to_float32_audio,
    pcm16_bytes_to_float32_audio,
)
from app.config import settings
from app.summarizer import summarize_transcript
from app.whisper_engine import whisper_engine

router = APIRouter()


class SummarizeRequest(BaseModel):
    transcript: str = Field(min_length=1)
    max_sentences: int = Field(default=8, ge=1, le=30)


def _remove_repeated_overlap(previous: str, current: str, max_overlap: int = 12) -> str:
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


@router.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model": whisper_engine.model_name,
        "device": whisper_engine.device,
        "compute_type": whisper_engine.compute_type,
        "language": whisper_engine.language,
    }


@router.post("/api/transcribe-file")
async def transcribe_file(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024

    if len(raw_bytes) > max_bytes:
        return JSONResponse(
            {"error": f"File melebihi batas {settings.max_upload_mb} MB."},
            status_code=413,
        )

    try:
        audio = await asyncio.to_thread(
            media_bytes_to_float32_audio,
            raw_bytes,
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
    except Exception as exc:
        return JSONResponse(
            {"error": f"Gagal memproses file: {exc}"},
            status_code=500,
        )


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

    sample_rate = settings.sample_rate
    chunk_samples = int(settings.realtime_chunk_seconds * sample_rate)
    overlap_samples = int(settings.realtime_overlap_seconds * sample_rate)
    step_samples = max(1, chunk_samples - overlap_samples)

    audio_buffer = np.array([], dtype=np.float32)
    previous_segment_text = ""

    async def transcribe_chunk(chunk: np.ndarray):
        nonlocal previous_segment_text

        if chunk.size == 0:
            return

        result = await asyncio.to_thread(
            whisper_engine.transcribe_sync,
            chunk,
            True,
            None,
        )
        text = result["text"].strip()
        if not text:
            return

        delta = _remove_repeated_overlap(previous_segment_text, text)
        previous_segment_text = text

        if delta:
            await websocket.send_json({
                "type": "segment",
                "text": delta,
                "language": result["language"],
            })

    try:
        await websocket.send_json({
            "type": "ready",
            "message": "Koneksi real-time siap.",
            "chunk_seconds": settings.realtime_chunk_seconds,
        })

        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes"):
                incoming = pcm16_bytes_to_float32_audio(message["bytes"])
                if incoming.size:
                    audio_buffer = np.concatenate((audio_buffer, incoming))

                while audio_buffer.size >= chunk_samples:
                    chunk = audio_buffer[:chunk_samples].copy()
                    audio_buffer = audio_buffer[step_samples:].copy()
                    await transcribe_chunk(chunk)

            elif message.get("text") == "EOF":
                if audio_buffer.size:
                    await transcribe_chunk(audio_buffer.copy())
                    audio_buffer = np.array([], dtype=np.float32)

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
