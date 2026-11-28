import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import numpy as np
import torch
import whisper

from app.audio_utils import media_bytes_to_float32_audio
from app.config import settings
from app.summarizer import summarize_transcript


class SummarizeRequest(BaseModel):
    transcript: str
    max_sentences: int = 5


def run_whisper_transcribe(model: whisper.Whisper, audio: np.ndarray) -> str:
    if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-4:
        return ""
    options: dict = {"fp16": False}
    if settings.whisper_language:
        options["language"] = settings.whisper_language
    result = model.transcribe(audio, **options)
    return (result.get("text") or "").strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    app.state.device = device
    app.state.whisper_model = whisper.load_model(settings.whisper_model, device=device)
    app.state.asr_lock = asyncio.Lock()
    yield
    app.state.whisper_model = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(title="Asisten Kuliah Whisper (Upload + Real-Time + Ringkas)", lifespan=lifespan)


HTML_UI = """<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Asisten Kuliah - Whisper STT &amp; Ringkas</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 860px; margin: 32px auto; padding: 0 16px; background: #0f172a; color: #f8fafc; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; margin-bottom: 16px; }
    button { background: #2563eb; color: #fff; border: none; padding: 9px 15px; border-radius: 6px; cursor: pointer; margin-right: 8px; margin-top: 6px; }
    button.secondary { background: #059669; }
    button.danger { background: #dc2626; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    textarea { width: 100%; min-height: 160px; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 8px; padding: 12px; box-sizing: border-box; line-height: 1.5; }
    .summary-box { background: #0f172a; border-left: 4px solid #10b981; padding: 14px; border-radius: 6px; white-space: pre-wrap; line-height: 1.6; }
    .status { color: #38bdf8; font-size: 14px; margin-bottom: 8px; }
  </style>
</head>
<body>
  <h2>Asisten Kuliah: Upload Audio/Video, Real-Time Dosen &amp; Ringkas</h2>

  <div class="card">
    <div class="status" id="status">Status: Siap</div>
    <div>
      <input type="file" id="fileInput" accept="audio/*,video/*" />
      <button id="uploadBtn">Transkrip File Suara/Video</button>
    </div>
    <div style="margin-top: 10px;">
      <button id="startMicBtn" class="secondary">Mulai Rekam Real-Time Dosen</button>
      <button id="stopMicBtn" class="danger" disabled>Stop Rekam</button>
    </div>
  </div>

  <div class="card">
    <label for="transcriptBox"><strong>Transcript Kuliah:</strong></label>
    <textarea id="transcriptBox" placeholder="Hasil transkrip akan muncul di sini..."></textarea>
    <button id="summarizeBtn" class="secondary">Ringkas Transcript di Akhir</button>
  </div>

  <div class="card">
    <strong>Hasil Ringkasan:</strong>
    <div id="summaryBox" class="summary-box" style="margin-top: 8px;">Belum ada ringkasan.</div>
  </div>

  <script>
    const statusEl = document.getElementById("status");
    const transcriptBox = document.getElementById("transcriptBox");
    const summaryBox = document.getElementById("summaryBox");
    const fileInput = document.getElementById("fileInput");
    const uploadBtn = document.getElementById("uploadBtn");
    const startMicBtn = document.getElementById("startMicBtn");
    const stopMicBtn = document.getElementById("stopMicBtn");
    const summarizeBtn = document.getElementById("summarizeBtn");

    let ws = null;
    let mediaRecorder = null;

    uploadBtn.addEventListener("click", async () => {
      const file = fileInput.files[0];
      if (!file) return alert("Pilih file suara atau video terlebih dahulu.");
      uploadBtn.disabled = true;
      statusEl.textContent = "Status: Memproses file suara/video dengan Whisper...";
      try {
        const formData = new FormData();
        formData.append("file", file);
        const res = await fetch("/api/transcribe-file", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Gagal memproses file");
        transcriptBox.value = data.transcript || "";
        statusEl.textContent = "Status: Transkripsi file selesai. Klik 'Ringkas Transcript di Akhir' jika perlu.";
      } catch (e) {
        statusEl.textContent = "Status: Error - " + e.message;
      } finally {
        uploadBtn.disabled = false;
      }
    });

    startMicBtn.addEventListener("click", async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
        ws = new WebSocket(`${wsProto}//${location.host}/ws/realtime`);
        ws.binaryType = "arraybuffer";

        ws.onopen = () => {
          statusEl.textContent = "Status: Merekam real-time pembicaraan dosen...";
          const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : "";
          mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);

          mediaRecorder.ondataavailable = async (ev) => {
            if (ev.data && ev.data.size > 0 && ws && ws.readyState === WebSocket.OPEN) {
              ws.send(await ev.data.arrayBuffer());
            }
          };
          mediaRecorder.onstop = () => {
            stream.getTracks().forEach((t) => t.stop());
            if (ws && ws.readyState === WebSocket.OPEN) {
              ws.send("EOF");
            }
          };
          mediaRecorder.start(500);
          startMicBtn.disabled = true;
          stopMicBtn.disabled = false;
        };

        ws.onmessage = (ev) => {
          const msg = JSON.parse(ev.data);
          if (msg.type === "segment" && msg.text) {
            transcriptBox.value += (transcriptBox.value ? " " : "") + msg.text;
            transcriptBox.scrollTop = transcriptBox.scrollHeight;
          } else if (msg.type === "done") {
            statusEl.textContent = "Status: Sesi rekam selesai. Siap diringkas di akhir.";
          }
        };

        ws.onclose = () => {
          startMicBtn.disabled = false;
          stopMicBtn.disabled = true;
        };
      } catch (err) {
        alert("Gagal mengakses mikrofon: " + err.message);
      }
    });

    stopMicBtn.addEventListener("click", () => {
      if (mediaRecorder && mediaRecorder.state !== "inactive") {
        mediaRecorder.stop();
      }
      startMicBtn.disabled = false;
      stopMicBtn.disabled = true;
    });

    summarizeBtn.addEventListener("click", async () => {
      const text = transcriptBox.value.trim();
      if (!text) return alert("Belum ada transcript untuk diringkas.");
      summarizeBtn.disabled = true;
      statusEl.textContent = "Status: Meringkas transcript...";
      try {
        const res = await fetch("/api/summarize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ transcript: text, max_sentences: 5 }),
        });
        const data = await res.json();
        const bullets = (data.bullet_points || []).map((b, i) => `${i + 1}. ${b}`).join("\\n");
        summaryBox.textContent = bullets || data.summary;
        statusEl.textContent = "Status: Ringkasan selesai.";
      } catch (e) {
        statusEl.textContent = "Status: Error meringkas - " + e.message;
      } finally {
        summarizeBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def home() -> HTMLResponse:
    return HTMLResponse(HTML_UI)


@app.post("/api/transcribe-file")
async def transcribe_file(file: UploadFile = File(...)) -> JSONResponse:
    raw_bytes = await file.read()
    try:
        audio = media_bytes_to_float32_audio(raw_bytes, sample_rate=settings.sample_rate)
    except Exception as exc:
        return JSONResponse({"error": f"Gagal mengekstrak audio: {exc}"}, status_code=400)

    async with app.state.asr_lock:
        text = await asyncio.to_thread(run_whisper_transcribe, app.state.whisper_model, audio)

    return JSONResponse({"filename": file.filename, "transcript": text})


@app.post("/api/summarize")
async def summarize_endpoint(payload: SummarizeRequest) -> JSONResponse:
    result = summarize_transcript(payload.transcript, max_sentences=payload.max_sentences)
    return JSONResponse(result)


@app.websocket("/ws/realtime")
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
        async with app.state.asr_lock:
            text = await asyncio.to_thread(run_whisper_transcribe, app.state.whisper_model, audio)
        if text:
            await websocket.send_json({"type": "segment", "text": text})

    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if "bytes" in msg and msg["bytes"]:
                chunks_buffer.append(msg["bytes"])
                current_bytes = sum(len(c) for c in chunks_buffer)
                if current_bytes >= min_bytes_threshold:
                    await flush_buffer()
            elif "text" in msg and msg["text"] == "EOF":
                await flush_buffer()
                await websocket.send_json({"type": "done"})
                break
    except WebSocketDisconnect:
        pass
    finally:
        await flush_buffer()