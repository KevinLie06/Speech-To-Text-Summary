from fastapi import APIRouter, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.audio_utils import media_bytes_to_float32_audio
from app.config import settings
from app.summarizer import summarize_transcript
from app.whisper_engine import whisper_engine

router = APIRouter()


class SummarizeRequest(BaseModel):
    transcript: str
    max_sentences: int = 5


@router.get("/health")
async def health_check() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "model": whisper_engine.model_name,
            "device": whisper_engine.device,
        }
    )


@router.post("/api/transcribe-file")
async def transcribe_file(file: UploadFile = File(...)) -> JSONResponse:
    raw_bytes = await file.read()
    try:
        audio = media_bytes_to_float32_audio(raw_bytes, sample_rate=settings.sample_rate)
    except Exception as exc:
        return JSONResponse({"error": f"Gagal mengekstrak audio: {exc}"}, status_code=400)

    text = await whisper_engine.transcribe(audio)
    return JSONResponse({"filename": file.filename, "transcript": text})


@router.post("/api/summarize")
async def summarize_endpoint(payload: SummarizeRequest) -> JSONResponse:
    result = summarize_transcript(payload.transcript, max_sentences=payload.max_sentences)
    return JSONResponse(result)


@router.websocket("/ws/realtime")
async def websocket_realtime(websocket: WebSocket) -> None:
    await websocket.accept()
    chunks_buffer: list[bytes] = []
    min_bytes_threshold = int(settings.realtime_buffer_seconds * 12000)

    async def flush_buffer() -> None:
        if not chunks_buffer:
            return
        combined = b"".join(chunks_buffer)
        chunks_buffer.clear()
        try:
            audio = media_bytes_to_float32_audio(combined, sample_rate=settings.sample_rate)
        except Exception:
            return
        if audio.size == 0:
            return
        text = await whisper_engine.transcribe(audio)
        if text:
            await websocket.send_json({"type": "segment", "text": text})

    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if "bytes" in msg and msg["bytes"]:
                chunks_buffer.append(msg["bytes"])
                if sum(len(c) for c in chunks_buffer) >= min_bytes_threshold:
                    await flush_buffer()
            elif "text" in msg and msg["text"] == "EOF":
                await flush_buffer()
                await websocket.send_json({"type": "done"})
                break
    except WebSocketDisconnect:
        pass
    finally:
        await flush_buffer()