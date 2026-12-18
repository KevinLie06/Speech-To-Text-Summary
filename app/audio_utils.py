import glob
import shutil
import subprocess
from pathlib import Path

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


class MediaDecodeError(RuntimeError):
    """FFmpeg tidak dapat membaca/mendekode media (file rusak atau format tidak didukung)."""


def _run_ffmpeg(
    input_arg: str,
    sample_rate: int,
    input_bytes: bytes | None = None,
) -> np.ndarray:
    reads_stdin = input_bytes is not None
    cmd = [
        resolve_ffmpeg(),
        "-hide_banner",
        "-loglevel", "error",
    ]
    if not reads_stdin:
        # Cegah FFmpeg membaca stdin proses server sebagai perintah interaktif.
        cmd.append("-nostdin")
    cmd += [
        "-i", input_arg,
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "f32le",
        "pipe:1",
    ]
    if reads_stdin:
        proc = subprocess.run(cmd, input=input_bytes, capture_output=True)
    else:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise MediaDecodeError(
            f"FFmpeg gagal membaca media (kode {proc.returncode}): "
            f"{detail or 'tanpa pesan error'}"
        )
    if not proc.stdout:
        return np.array([], dtype=np.float32)

    # Buang sisa byte jika panjang output bukan kelipatan 4 (float32).
    usable = len(proc.stdout) - (len(proc.stdout) % 4)
    return np.frombuffer(proc.stdout[:usable], dtype="<f4").astype(np.float32, copy=False)


def media_file_to_float32_audio(
    path: str | Path,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Decode an audio/video file on disk into mono float32 PCM.

    Membaca dari path (bukan pipe) sehingga FFmpeg bisa melakukan seek. Ini
    penting untuk MP4/M4A/MOV yang metadata-nya (moov atom) berada di akhir
    file; jika dialirkan lewat stdin, FFmpeg menghasilkan audio kosong tanpa
    pesan error.
    """
    return _run_ffmpeg(str(path), sample_rate)


def media_bytes_to_float32_audio(
    media_bytes: bytes,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Decode audio/video bytes into mono float32 PCM (via stdin pipe).

    Cocok untuk data kecil. Untuk file besar atau MP4/M4A gunakan
    media_file_to_float32_audio().
    """
    if not media_bytes:
        return np.array([], dtype=np.float32)
    return _run_ffmpeg("pipe:0", sample_rate, input_bytes=media_bytes)


def pcm16_bytes_to_float32_audio(pcm_bytes: bytes) -> np.ndarray:
    """Convert raw little-endian PCM16 bytes from the browser to float32."""
    if not pcm_bytes:
        return np.array([], dtype=np.float32)

    usable_length = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_length == 0:
        return np.array([], dtype=np.float32)

    pcm = np.frombuffer(pcm_bytes[:usable_length], dtype="<i2")
    return pcm.astype(np.float32) / 32768.0
