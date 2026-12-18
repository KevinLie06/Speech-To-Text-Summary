from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.refine import refine_manager
from app.routes import router
from app.whisper_engine import whisper_engine

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    whisper_engine.load()
    yield
    refine_manager.shutdown()
    whisper_engine.unload()


app = FastAPI(
    title="Lecture AI Assistant",
    description="Audio/video transcription, realtime speech recognition, and AI lecture notes.",
    version="2.0.0",
    lifespan=lifespan,
)

app.include_router(router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC_DIR / "index.html")
