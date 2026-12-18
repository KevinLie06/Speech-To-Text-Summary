import re
from collections import Counter
from typing import Callable

from openai import OpenAI

from app.config import settings


# Prompt ringkasan. Ubah teks ini untuk mengganti gaya hasil ringkasan.
SYSTEM_PROMPT = """
Anda adalah asisten yang meringkas transkrip.
Tulis SATU ringkasan singkat dari transkrip yang diberikan.

Aturan:
1. Panjang ringkasan 1 paragraf (3-5 kalimat). Untuk transkrip yang panjang, boleh
   sampai 3 paragraf pendek.
2. Tulis sebagai teks biasa: tanpa judul, tanpa heading, tanpa bullet point, dan
   tanpa format Markdown (tanpa tanda #, *, atau -).
3. Sampaikan inti isi transkrip dengan kalimat sendiri. Jangan mengulang isi
   kalimat per kalimat.
4. Jangan menambahkan fakta, angka, nama, atau kesimpulan yang tidak ada di transkrip.
5. Pertahankan istilah teknis, nama, dan angka penting apa adanya.
6. Gunakan Bahasa Indonesia yang natural.
"""


def _pack(pieces: list[str], max_chars: int, separator: str) -> list[str]:
    """Gabungkan potongan berurutan selama panjangnya tidak melebihi max_chars."""
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}{separator}{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def _split_long(text: str, max_chars: int) -> list[str]:
    """Pecah teks panjang di batas kalimat, lalu kata; potong paksa hanya sebagai upaya terakhir."""
    if len(text) <= max_chars:
        return [text]

    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
    if len(sentences) > 1:
        parts = [part for s in sentences for part in _split_long(s, max_chars)]
        return _pack(parts, max_chars, " ")

    words = text.split()
    if len(words) > 1:
        parts = [part for w in words for part in _split_long(w, max_chars)]
        return _pack(parts, max_chars, " ")

    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]


def _split_text(text: str, max_chars: int) -> list[str]:
    paragraphs = [
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]
    pieces = [part for p in paragraphs for part in _split_long(p, max_chars)]
    return _pack(pieces, max_chars, "\n\n")


def _fallback_extractive_summary(transcript: str, max_sentences: int = 8) -> list[str]:
    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+", transcript)
        if len(s.strip().split()) >= 4
    ]
    if not sentences:
        return [transcript[:1200]]

    stopwords = {
        "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan",
        "pada", "adalah", "atau", "juga", "karena", "jadi", "kita", "saya",
        "anda", "the", "and", "is", "are", "to", "of", "in", "for", "on",
        "with", "that", "this",
    }
    words = re.findall(r"\w+", transcript.lower())
    freq = Counter(w for w in words if w not in stopwords and len(w) > 2)

    scored = []
    for idx, sentence in enumerate(sentences):
        tokens = re.findall(r"\w+", sentence.lower())
        if not tokens:
            continue
        score = sum(freq.get(token, 0) for token in tokens) / (len(tokens) ** 0.5)
        scored.append((score, idx, sentence))

    selected = sorted(scored, reverse=True)[:max_sentences]
    return [item[2] for item in sorted(selected, key=lambda item: item[1])]


def resolve_provider() -> str:
    """Tentukan penyedia ringkasan dari SUMMARY_PROVIDER dan key yang tersedia."""
    choice = settings.summary_provider
    if choice == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("SUMMARY_PROVIDER=gemini tetapi GEMINI_API_KEY kosong.")
        return "gemini"
    if choice == "openai":
        if not settings.openai_api_key:
            raise ValueError("SUMMARY_PROVIDER=openai tetapi OPENAI_API_KEY kosong.")
        return "openai"
    if choice == "extractive":
        return "extractive"
    if choice != "auto":
        raise ValueError(
            f"SUMMARY_PROVIDER '{choice}' tidak dikenal. Pilihan: auto, gemini, openai, extractive."
        )
    if settings.gemini_api_key:
        return "gemini"
    if settings.openai_api_key:
        return "openai"
    return "extractive"


GenerateFn = Callable[[str, str, int], str]


def _generator_for(provider: str) -> tuple[GenerateFn, str]:
    """Kembalikan fungsi generate(instructions, text, max_output_tokens) -> str."""
    if provider == "gemini":
        # Gemini lewat endpoint yang kompatibel dengan OpenAI (Chat Completions).
        client = OpenAI(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_base_url,
            timeout=settings.summary_timeout_seconds,
            max_retries=2,  # 503 "high demand" biasanya sementara
        )
        model = settings.gemini_model

        def generate(instructions: str, text: str, max_output_tokens: int) -> str:
            extra = {}
            if settings.gemini_reasoning_effort:
                extra["reasoning_effort"] = settings.gemini_reasoning_effort
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": text},
                ],
                # Token "thinking" ikut dihitung; beri ruang tambahan agar jawaban tidak terpotong.
                max_tokens=max_output_tokens + 2048,
                **extra,
            )
            choice = response.choices[0]
            content = (choice.message.content or "").strip()
            if not content:
                raise RuntimeError(
                    f"Gemini tidak mengembalikan teks (finish_reason={choice.finish_reason})."
                )
            return content

        return generate, model

    client = OpenAI(api_key=settings.openai_api_key, timeout=settings.summary_timeout_seconds)
    model = settings.openai_model

    def generate(instructions: str, text: str, max_output_tokens: int) -> str:
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=text,
            max_output_tokens=max_output_tokens,
        )
        return response.output_text.strip()

    return generate, model


def summarize_transcript(transcript: str, max_sentences: int = 8) -> dict:
    cleaned = re.sub(r"\s+", " ", (transcript or "")).strip()
    if not cleaned:
        return {
            "summary": "Tidak ada transkrip yang dapat diringkas.",
            "bullet_points": [],
            "word_count": 0,
            "provider": "none",
        }

    word_count = len(cleaned.split())

    provider = resolve_provider()

    # Tanpa API key, pakai ringkasan ekstraktif lokal yang transparan.
    if provider == "extractive":
        bullets = _fallback_extractive_summary(cleaned, max_sentences)
        return {
            "summary": (
                "API key ringkasan (GEMINI_API_KEY / OPENAI_API_KEY) belum diatur. "
                "Ini adalah ringkasan ekstraktif sederhana, bukan ringkasan generatif.\n\n"
                + "\n".join(f"- {item}" for item in bullets)
            ),
            "bullet_points": bullets,
            "word_count": word_count,
            "provider": "extractive_fallback",
        }

    generate, model_name = _generator_for(provider)
    # Pakai teks asli (bukan `cleaned`) agar batas paragraf tetap terbaca.
    chunks = _split_text(transcript.strip(), settings.summary_max_chars_per_chunk)

    if len(chunks) > settings.summary_max_chunks:
        raise ValueError(
            f"Transkrip terlalu panjang ({len(chunks)} bagian). "
            "Naikkan SUMMARY_MAX_CHUNKS atau ringkas transkrip terlebih dahulu."
        )

    if len(chunks) == 1:
        summary = generate(SYSTEM_PROMPT, chunks[0], 1000)
    else:
        # Transkrip panjang: ringkas per bagian, lalu gabungkan jadi satu ringkasan.
        partials = []
        for index, chunk in enumerate(chunks, start=1):
            partials.append(generate(
                f"Ringkas bagian {index}/{len(chunks)} dari sebuah transkrip dalam 3-5 kalimat "
                "teks biasa (tanpa Markdown). Pertahankan istilah, nama, dan angka penting. "
                "Jangan menambahkan informasi yang tidak ada di bagian ini.",
                chunk,
                800,
            ))

        summary = generate(
            SYSTEM_PROMPT + (
                "\nInput berikut adalah ringkasan dari beberapa bagian transkrip yang sama, "
                "berurutan. Gabungkan menjadi satu ringkasan utuh tanpa duplikasi."
            ),
            "\n\n".join(partials),
            1200,
        )

    return {
        "summary": summary,
        "bullet_points": [],
        "word_count": word_count,
        "provider": f"{provider}:{model_name}",
    }
