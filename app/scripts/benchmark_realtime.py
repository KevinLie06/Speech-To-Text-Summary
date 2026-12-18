"""Benchmark pipeline REAL-TIME dari file audio.

Berbeda dengan benchmark_models.py (mode file: beam 3, VAD, seluruh audio
sekaligus), skrip ini menjalankan RealtimeTranscriber yang SAMA dengan
endpoint /ws/realtime: audio dipotong per paket 4096 sampel seperti dari
browser, inference per jendela, hasil sementara (partial), dan penghapusan
overlap. Jadi WER dan latency yang dilaporkan = yang dialami user.

Latency disimulasikan dengan jam virtual, model server satu-thread:
- paket ke-i "tiba" pada waktu (akhir sampel paket) / sample_rate,
- server baru memproses paket setelah tiba DAN setelah inference sebelumnya
  selesai (antrian), lalu waktu bertambah sebesar inference yang terukur,
- latency sebuah hasil = waktu hasil selesai - waktu audio terakhirnya tiba.
Tidak termasuk jaringan dan buffer capture browser (~256 ms untuk 4096 sampel).

Contoh:
    python -m app.scripts.benchmark_realtime --manifest app/scripts/test_manifest.json
    python -m app.scripts.benchmark_realtime --manifest m.json --models base small --no-vad
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from app.audio_utils import media_file_to_float32_audio
from app.config import settings
from app.realtime import RealtimeTranscriber
from app.scripts.benchmark_models import check_audio_files, load_manifest, normalize_text
from app.whisper_engine import FasterWhisperEngine

try:
    import jiwer
except ImportError as exc:  # pragma: no cover
    raise SystemExit("jiwer dibutuhkan: python -m pip install jiwer") from exc


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q / 100 * len(ordered)) - 1))
    return ordered[index]


def summarize_latency(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "count": len(values),
        "mean": round(float(np.mean(values)), 3),
        "p50": round(percentile(values, 50), 3),
        "p95": round(percentile(values, 95), 3),
        "max": round(max(values), 3),
    }


def simulate_stream(
    engine: FasterWhisperEngine,
    audio: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any]:
    sample_rate = settings.sample_rate
    packet = args.packet_samples
    session = RealtimeTranscriber(
        transcribe=lambda chunk: engine.transcribe_sync(chunk, True, None),
        sample_rate=sample_rate,
        chunk_seconds=args.chunk_seconds,
        overlap_seconds=args.overlap_seconds,
        partial_seconds=args.partial_seconds,
    )

    def arrival(sample_index: int) -> float:
        # Sampel tiba bersama paketnya, yaitu saat paket itu penuh.
        packet_end = min(math.ceil(sample_index / packet) * packet, audio.size)
        return packet_end / sample_rate

    clock = 0.0
    final_texts: list[str] = []
    segment_latency: list[float] = []
    partial_latency: list[float] = []
    inference_total = 0.0
    first_text_at: float | None = None

    def consume(events) -> None:
        nonlocal clock, inference_total, first_text_at
        for event in events:
            clock += event.inference_seconds
            inference_total += event.inference_seconds
            if not event.text:
                continue
            latency = clock - arrival(event.audio_end_sample)
            if first_text_at is None:
                first_text_at = clock
            if event.type == "segment":
                final_texts.append(event.text)
                segment_latency.append(latency)
            else:
                partial_latency.append(latency)

    for start in range(0, audio.size, packet):
        end = min(start + packet, audio.size)
        clock = max(clock, end / sample_rate)  # tunggu paket tiba
        session.add_audio(audio[start:end])
        consume(session.process())

    clock = max(clock, audio.size / sample_rate)
    consume(session.finish())

    duration = audio.size / sample_rate
    return {
        "hypothesis": " ".join(final_texts).strip(),
        "segment_latency": segment_latency,
        "partial_latency": partial_latency,
        "inference_seconds": inference_total,
        "audio_seconds": duration,
        "first_text_seconds": first_text_at,
        # Waktu menunggu setelah audio selesai sampai hasil terakhir keluar.
        "finish_delay_seconds": max(0.0, clock - duration),
    }


def error_details(reference: str, hypothesis: str) -> tuple[Any, list[dict[str, str]]]:
    output = jiwer.process_words(reference, hypothesis)
    ref_words, hyp_words = output.references[0], output.hypotheses[0]
    errors = []
    for chunk in output.alignments[0]:
        if chunk.type == "equal":
            continue
        errors.append({
            "type": {"substitute": "substitution", "delete": "deletion", "insert": "insertion"}[chunk.type],
            "reference": " ".join(ref_words[chunk.ref_start_idx:chunk.ref_end_idx]),
            "hypothesis": " ".join(hyp_words[chunk.hyp_start_idx:chunk.hyp_end_idx]),
        })
    return output, errors


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    refs = [row["reference"] for row in rows]
    hyps = [row["hypothesis"] for row in rows]
    words = jiwer.process_words(refs, hyps)
    audio_seconds = sum(row["audio_seconds"] for row in rows)
    inference_seconds = sum(row["inference_seconds"] for row in rows)
    segment_latency = [v for row in rows for v in row["_segment_latency"]]
    partial_latency = [v for row in rows for v in row["_partial_latency"]]
    rtf = inference_seconds / max(audio_seconds, 1e-9)

    substitutions = Counter(
        f"{e['reference']} -> {e['hypothesis']}"
        for row in rows for e in row["errors"] if e["type"] == "substitution"
    )
    deletions = Counter(e["reference"] for row in rows for e in row["errors"] if e["type"] == "deletion")
    insertions = Counter(e["hypothesis"] for row in rows for e in row["errors"] if e["type"] == "insertion")

    return {
        "samples": len(rows),
        "audio_seconds": round(audio_seconds, 2),
        "reference_words": words.hits + words.substitutions + words.deletions,
        "wer_percent": round(words.wer * 100, 2),
        "cer_percent": round(jiwer.cer(refs, hyps) * 100, 2),
        "substitutions": words.substitutions,
        "deletions": words.deletions,
        "insertions": words.insertions,
        "hits": words.hits,
        "inference_seconds": round(inference_seconds, 2),
        "rtf": round(rtf, 3),
        "segment_latency_s": summarize_latency(segment_latency),
        "partial_latency_s": summarize_latency(partial_latency),
        "top_substitutions": substitutions.most_common(15),
        "top_deletions": deletions.most_common(15),
        "top_insertions": insertions.most_common(15),
    }


def evaluate_model(model_name: str, samples: list[dict[str, str]], args) -> dict[str, Any]:
    engine = FasterWhisperEngine(
        model_name=model_name,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language or None,
        cpu_threads=args.cpu_threads,
        realtime_vad=args.vad,
    )
    engine.load()

    prepared = [
        (item, media_file_to_float32_audio(Path(item["audio_path"]), settings.sample_rate))
        for item in samples
    ]

    # Pemanasan: inference pertama lebih lambat, jangan ikut diukur.
    if prepared:
        warm = prepared[0][1][: int(args.chunk_seconds * settings.sample_rate)]
        engine.transcribe_sync(warm, True, None)

    rows = []
    for item, audio in prepared:
        sim = simulate_stream(engine, audio, args)
        reference = normalize_text(item["reference"])
        hypothesis = normalize_text(sim["hypothesis"])
        words, errors = error_details(reference, hypothesis)
        rows.append({
            "audio_path": item["audio_path"],
            "condition": item["condition"],
            "audio_seconds": round(sim["audio_seconds"], 2),
            "inference_seconds": round(sim["inference_seconds"], 3),
            "rtf": round(sim["inference_seconds"] / max(sim["audio_seconds"], 1e-9), 3),
            "wer_percent": round(words.wer * 100, 2),
            "first_text_seconds": None if sim["first_text_seconds"] is None
            else round(sim["first_text_seconds"], 3),
            "finish_delay_seconds": round(sim["finish_delay_seconds"], 3),
            "segment_latency_s": summarize_latency(sim["segment_latency"]),
            "partial_latency_s": summarize_latency(sim["partial_latency"]),
            "reference": reference,
            "hypothesis": hypothesis,
            "errors": errors,
            "_segment_latency": sim["segment_latency"],
            "_partial_latency": sim["partial_latency"],
        })

    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_condition[row["condition"]].append(row)

    result = {
        "model": model_name,
        "device": engine.device,
        "compute_type": engine.compute_type,
        "language": engine.language,
        "pipeline": {
            "chunk_seconds": args.chunk_seconds,
            "overlap_seconds": args.overlap_seconds,
            "partial_seconds": args.partial_seconds,
            "vad": args.vad,
            "packet_samples": args.packet_samples,
            "beam_size": 1,
        },
        "overall": aggregate(rows),
        "conditions": {name: aggregate(group) for name, group in by_condition.items()},
        "samples": [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows],
    }
    engine.unload()
    return result


def fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def print_table(results: list[dict[str, Any]]) -> None:
    header = (
        f"{'Model':<8} {'Condition':<16} {'N':>3} {'Audio(s)':>8} {'WER%':>7} {'CER%':>7} "
        f"{'S/D/I':>10} {'RTF':>6} {'SegLat':>7} {'SegP95':>7} {'PartLat':>8}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for result in results:
        groups = list(result["conditions"].items())
        if len(groups) > 1:
            groups.append(("ALL", result["overall"]))
        for name, stats in groups:
            sdi = f"{stats['substitutions']}/{stats['deletions']}/{stats['insertions']}"
            print(
                f"{result['model']:<8} {name:<16} {stats['samples']:>3} {stats['audio_seconds']:>8} "
                f"{stats['wer_percent']:>7} {stats['cer_percent']:>7} {sdi:>10} {stats['rtf']:>6} "
                f"{fmt(stats['segment_latency_s']['mean']):>7} {fmt(stats['segment_latency_s']['p95']):>7} "
                f"{fmt(stats['partial_latency_s']['mean']):>8}"
            )
    print("-" * len(header))
    print("SegLat/SegP95 = latency hasil final (rata-rata/p95, detik); PartLat = latency hasil sementara.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pipeline real-time: WER, CER, S/D/I, latency, RTF.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=[settings.asr_model])
    parser.add_argument("--device", default=settings.asr_device)
    parser.add_argument("--compute-type", default=settings.asr_compute_type)
    parser.add_argument("--language", default=settings.asr_language)
    parser.add_argument("--cpu-threads", type=int, default=settings.asr_cpu_threads)
    parser.add_argument("--chunk-seconds", type=float, default=settings.realtime_chunk_seconds)
    parser.add_argument("--overlap-seconds", type=float, default=settings.realtime_overlap_seconds)
    parser.add_argument("--partial-seconds", type=float, default=settings.realtime_partial_seconds)
    parser.add_argument("--vad", action=argparse.BooleanOptionalAction, default=settings.realtime_vad)
    parser.add_argument("--packet-samples", type=int, default=4096,
                        help="Ukuran paket audio, sama dengan buffer AudioWorklet di browser.")
    parser.add_argument("--out", type=Path, default=Path("app/scripts/benchmark_realtime_result.json"))
    args = parser.parse_args()

    samples = load_manifest(args.manifest)
    if not samples:
        raise ValueError("Manifest kosong.")
    check_audio_files(samples)

    results = [evaluate_model(name, samples, args) for name in args.models]
    print_table(results)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to: {args.out}")


if __name__ == "__main__":
    main()
