"""Buat kondisi eksperimen "background noise" dari rekaman bersih.

Untuk setiap audio di manifest (kondisi baseline) dan setiap SNR yang diminta,
skrip ini mencampur noise lalu menulis WAV 16 kHz mono baru, plus manifest
gabungan: baseline + kondisi noise (kolom `condition`, mis. "noise_snr10").

Noise bisa berupa white noise (default, seed tetap agar reproducible) atau
rekaman noise nyata (--noise-file, mis. suara kelas/kafe), yang diulang
sepanjang audio.

Contoh:
    python -m app.scripts.make_noisy_audio --manifest app/scripts/test_manifest.json --snr 20 10 5
    python -m app.scripts.make_noisy_audio --manifest m.json --snr 10 --noise-file noise/kelas.wav
"""
import argparse
import json
import wave
from pathlib import Path

import numpy as np

from app.audio_utils import media_file_to_float32_audio
from app.config import settings
from app.scripts.benchmark_models import check_audio_files, load_manifest


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Skalakan noise agar 10*log10(P_clean / P_noise) = snr_db, lalu campur."""
    if noise.size < clean.size:
        noise = np.tile(noise, int(np.ceil(clean.size / noise.size)))
    noise = noise[:clean.size]

    clean_power = float(np.mean(clean ** 2))
    noise_power = float(np.mean(noise ** 2))
    if clean_power == 0 or noise_power == 0:
        return clean.copy()

    scale = np.sqrt(clean_power / (noise_power * 10 ** (snr_db / 10)))
    mixed = clean + scale * noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:  # cegah clipping; SNR tetap sama karena keduanya diskalakan
        mixed = mixed / peak
    return mixed.astype(np.float32)


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="Tambahkan background noise pada SNR tertentu.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snr", type=float, nargs="+", default=[20.0, 10.0, 5.0])
    parser.add_argument("--noise-file", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("test_audio/noisy"))
    parser.add_argument("--out-manifest", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sample_rate = settings.sample_rate
    samples = [s for s in load_manifest(args.manifest) if s["condition"] == "baseline"]
    if not samples:
        raise ValueError("Tidak ada sampel dengan condition 'baseline' di manifest.")
    check_audio_files(samples)

    rng = np.random.default_rng(args.seed)
    noise_source = None
    if args.noise_file:
        noise_source = media_file_to_float32_audio(args.noise_file, sample_rate)
        if noise_source.size == 0:
            raise ValueError(f"Noise file kosong: {args.noise_file}")

    label = args.noise_file.stem if args.noise_file else "white"
    combined = [dict(s) for s in samples]

    for item in samples:
        clean = media_file_to_float32_audio(Path(item["audio_path"]), sample_rate)
        for snr in args.snr:
            noise = noise_source if noise_source is not None else rng.standard_normal(clean.size)
            mixed = mix_at_snr(clean, noise.astype(np.float32), snr)
            snr_tag = f"{snr:g}".replace(".", "_")
            out_path = args.out_dir / f"{Path(item['audio_path']).stem}_{label}_snr{snr_tag}.wav"
            write_wav(out_path, mixed, sample_rate)
            combined.append({
                "audio_path": out_path.as_posix(),
                "reference": item["reference"],
                "condition": f"noise_{label}_snr{snr_tag}",
            })
            print(f"  {out_path}  (SNR {snr:g} dB)")

    out_manifest = args.out_manifest or args.manifest.with_name(args.manifest.stem + "_with_noise.json")
    out_manifest.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nManifest gabungan: {out_manifest} ({len(combined)} sampel)")


if __name__ == "__main__":
    main()
