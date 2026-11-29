import glob
import shutil
import subprocess
import numpy as np


def resolve_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found

    patterns = [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\Users\*\AppData\Local\Microsoft\WinGet\Packages\*FFmpeg*\*\bin\ffmpeg.exe",
    ]
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            return matches[0]

    raise FileNotFoundError(
        "FFmpeg tidak ditemukan. Install FFmpeg dan pastikan folder bin masuk PATH."
    )


def media_bytes_to_float32_audio(
    media_bytes: bytes,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Decode audio/video bytes into mono float32 PCM at the requested sample rate."""
    if not media_bytes:
        return np.array([], dtype=np.float32)

    cmd = [
        resolve_ffmpeg(),
        "-hide_banner",
        "-loglevel", "error",
        "-i", "pipe:0",
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        input=media_bytes,
        capture_output=True,
        check=True,
    )
    if not proc.stdout:
        return np.array([], dtype=np.float32)

    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32, copy=False)


def pcm16_bytes_to_float32_audio(pcm_bytes: bytes) -> np.ndarray:
    """Convert raw little-endian PCM16 bytes from the browser to float32."""
    if not pcm_bytes:
        return np.array([], dtype=np.float32)

    usable_length = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_length == 0:
        return np.array([], dtype=np.float32)

    pcm = np.frombuffer(pcm_bytes[:usable_length], dtype="<i2")
    return pcm.astype(np.float32) / 32768.0
