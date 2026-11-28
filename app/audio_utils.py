import glob
import shutil
import subprocess
import numpy as np


def resolve_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for pattern in [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\Users\*\AppData\Local\Microsoft\WinGet\Packages\*FFmpeg*\*\bin\ffmpeg.exe",
    ]:
        matches = glob.glob(pattern)
        if matches:
            return matches[0]
    raise FileNotFoundError("ffmpeg tidak ditemukan. Pastikan FFmpeg sudah terpasang.")


def media_bytes_to_float32_audio(media_bytes: bytes, sample_rate: int = 16000) -> np.ndarray:
    """Ekstrak audio mono 16kHz float32 dari bytes file/stream suara atau video."""
    if not media_bytes:
        return np.array([], dtype=np.float32)

    ffmpeg_bin = resolve_ffmpeg()
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=media_bytes, capture_output=True, check=True)
    if not proc.stdout:
        return np.array([], dtype=np.float32)

    pcm_int16 = np.frombuffer(proc.stdout, dtype=np.int16)
    return pcm_int16.astype(np.float32) / 32768.0