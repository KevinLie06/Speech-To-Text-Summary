import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from faster_whisper import WhisperModel

from app.audio_utils import media_file_to_float32_audio
from app.config import settings

try:
    import jiwer
    HAS_JIWER = True
except ImportError:
    HAS_JIWER = False


def normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def levenshtein_wer(references: list[str], hypotheses: list[str]) -> float:
    total_words = 0
    total_errors = 0

    for reference, hypothesis in zip(references, hypotheses):
        ref_words = reference.split()
        hyp_words = hypothesis.split()
        total_words += len(ref_words)

        previous = list(range(len(hyp_words) + 1))
        for i, ref_word in enumerate(ref_words, start=1):
            current = [i]
            for j, hyp_word in enumerate(hyp_words, start=1):
                substitution = previous[j - 1] + (ref_word != hyp_word)
                insertion = current[j - 1] + 1
                deletion = previous[j] + 1
                current.append(min(substitution, insertion, deletion))
            previous = current

        total_errors += previous[-1]

    return total_errors / max(total_words, 1) * 100.0


def compute_wer(references: list[str], hypotheses: list[str]) -> float:
    refs = [normalize_text(item) for item in references]
    hyps = [normalize_text(item) for item in hypotheses]
    if HAS_JIWER:
        return float(jiwer.wer(refs, hyps) * 100.0)
    return levenshtein_wer(refs, hyps)


def load_manifest(path: Path) -> list[dict[str, str]]:
    """Baca manifest JSON/CSV. Kolom `condition` opsional (default "baseline")
    untuk mengelompokkan kondisi eksperimen (mis. clean, noise, fast_speech)."""
    if path.suffix.lower() == ".json":
        # utf-8-sig: terima file ber-BOM (Notepad/PowerShell di Windows).
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))

    return [
        {
            "audio_path": item["audio_path"],
            "reference": item["reference"],
            "condition": (item.get("condition") or "baseline").strip(),
        }
        for item in rows
    ]


def check_audio_files(samples: list[dict[str, str]]) -> None:
    missing = [item["audio_path"] for item in samples if not Path(item["audio_path"]).is_file()]
    if missing:
        raise FileNotFoundError(
            "File audio berikut tidak ditemukan (path dibaca relatif terhadap "
            "folder tempat perintah dijalankan, biasanya root proyek):\n  - "
            + "\n  - ".join(missing)
        )


def transcribe(model: WhisperModel, audio: np.ndarray, language: str | None) -> str:
    segments, _ = model.transcribe(
        audio,
        language=language,
        task="transcribe",
        beam_size=3,
        best_of=3,
        temperature=0.0,
        condition_on_previous_text=True,
        vad_filter=True,
        without_timestamps=True,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def evaluate_model(
    model_name: str,
    samples: list[dict[str, str]],
    device: str,
    compute_type: str,
    language: str | None,
    cpu_threads: int,
) -> dict[str, Any]:
    load_start = time.perf_counter()
    model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads if device == "cpu" else 0,
    )
    load_seconds = time.perf_counter() - load_start

    prepared = []
    total_audio_seconds = 0.0
    for item in samples:
        audio_path = Path(item["audio_path"])
        audio = media_file_to_float32_audio(audio_path, settings.sample_rate)
        duration = audio.size / settings.sample_rate
        prepared.append((item, audio, duration))
        total_audio_seconds += duration

    # Warm up separately; do not include this run in measured inference time.
    if prepared:
        transcribe(model, prepared[0][1], language)

    references, hypotheses, sample_results = [], [], []
    total_inference_seconds = 0.0

    for item, audio, duration in prepared:
        start = time.perf_counter()
        hypothesis = transcribe(model, audio, language)
        inference_seconds = time.perf_counter() - start

        references.append(item["reference"])
        hypotheses.append(hypothesis)
        total_inference_seconds += inference_seconds

        sample_results.append({
            "audio_path": item["audio_path"],
            "audio_seconds": round(duration, 2),
            "inference_seconds": round(inference_seconds, 2),
            "wer_percent": round(
                compute_wer([item["reference"]], [hypothesis]), 2
            ),
            "reference": normalize_text(item["reference"]),
            "hypothesis": normalize_text(hypothesis),
        })

    wer = compute_wer(references, hypotheses)
    rtf = total_inference_seconds / max(total_audio_seconds, 1e-9)

    del model

    return {
        "model": model_name,
        "device": device,
        "compute_type": compute_type,
        "load_seconds": round(load_seconds, 2),
        "audio_seconds": round(total_audio_seconds, 2),
        "inference_seconds": round(total_inference_seconds, 2),
        "rtf": round(rtf, 3),
        "speed_x": round(1 / max(rtf, 1e-9), 2),
        "wer_percent": round(wer, 2),
        "samples": sample_results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark faster-whisper: WER, RTF, model load, and inference."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["base", "small"])
    parser.add_argument("--device", default=settings.asr_device)
    parser.add_argument("--compute-type", default=settings.asr_compute_type)
    parser.add_argument("--language", default=settings.asr_language)
    parser.add_argument("--cpu-threads", type=int, default=settings.asr_cpu_threads)
    parser.add_argument(
        "--out", type=Path, default=Path("app/scripts/benchmark_result.json")
    )
    args = parser.parse_args()

    samples = load_manifest(args.manifest)
    if not samples:
        raise ValueError("Manifest kosong.")

    check_audio_files(samples)

    results = [
        evaluate_model(
            model_name,
            samples,
            args.device,
            args.compute_type,
            args.language,
            args.cpu_threads,
        )
        for model_name in args.models
    ]

    print(
        f"\nDevice: {args.device} | Compute: {args.compute_type} | "
        f"Samples: {len(samples)} | WER: {'jiwer' if HAS_JIWER else 'fallback'}"
    )
    print("-" * 94)
    print(
        f"{'Model':<12} {'Load(s)':<10} {'Audio(s)':<10} {'Infer(s)':<10} "
        f"{'RTF':<9} {'Speed(x)':<10} {'WER(%)':<8}"
    )
    print("-" * 94)

    for result in results:
        print(
            f"{result['model']:<12} {result['load_seconds']:<10} "
            f"{result['audio_seconds']:<10} {result['inference_seconds']:<10} "
            f"{result['rtf']:<9} {result['speed_x']:<10} "
            f"{result['wer_percent']:<8}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nResults saved to: {args.out}")


if __name__ == "__main__":
    main()
