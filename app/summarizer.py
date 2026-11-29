import re
from collections import Counter
from openai import OpenAI

from app.config import settings


SYSTEM_PROMPT = """
Anda adalah asisten akademik yang ahli menyusun catatan perkuliahan.
Tugas Anda adalah mengubah transkrip dosen menjadi catatan belajar yang akurat,
terstruktur, mudah dipahami, dan tetap setia pada isi transkrip.

Aturan wajib:
1. Jangan menambahkan fakta, definisi, rumus, angka, nama, atau contoh yang tidak
   didukung transkrip. Jika bagian tidak jelas, tandai sebagai "perlu diverifikasi".
2. Perbaiki pengulangan lisan dan tata bahasa seperlunya tanpa mengubah makna.
3. Pertahankan istilah teknis, nama orang, istilah bahasa Inggris, angka, dan rumus.
4. Jangan menghilangkan penjelasan penting hanya demi membuat ringkasan pendek.
5. Gunakan Bahasa Indonesia yang natural. Pertahankan istilah teknis dalam bahasa aslinya.
6. Buat hasil dalam Markdown dengan struktur:
   # Judul Materi
   ## Gambaran Umum
   ## Pembahasan per Topik
   ## Konsep dan Istilah Penting
   ## Contoh atau Studi Kasus (jika ada di transkrip)
   ## Kesimpulan
   ## Hal yang Perlu Diingat untuk Ujian
7. Jika transkrip tidak membahas salah satu bagian, jangan mengarang bagian tersebut.
8. Gunakan bullet points untuk rincian, dan paragraf untuk penjelasan konsep.
"""


def _split_text(text: str, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(paragraph), max_chars):
                chunks.append(paragraph[start:start + max_chars])
            continue

        candidate = f"{current}\n\n{paragraph}".strip()
        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = paragraph
        else:
            current = candidate

    if current:
        chunks.append(current)
    return chunks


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

    # Without an API key, use a transparent extractive fallback.
    if not settings.openai_api_key:
        bullets = _fallback_extractive_summary(cleaned, max_sentences)
        return {
            "summary": (
                "OPENAI_API_KEY belum diatur. Ini adalah ringkasan ekstraktif sederhana, "
                "bukan ringkasan generatif setara GPT.\n\n"
                + "\n".join(f"- {item}" for item in bullets)
            ),
            "bullet_points": bullets,
            "word_count": word_count,
            "provider": "extractive_fallback",
        }

    client = OpenAI(api_key=settings.openai_api_key)
    chunks = _split_text(cleaned, settings.summary_max_chars_per_chunk)

    if len(chunks) > settings.summary_max_chunks:
        raise ValueError(
            f"Transkrip terlalu panjang ({len(chunks)} bagian). "
            "Naikkan SUMMARY_MAX_CHUNKS atau ringkas transkrip terlebih dahulu."
        )

    if len(chunks) == 1:
        response = client.responses.create(
            model=settings.openai_model,
            instructions=SYSTEM_PROMPT,
            input=chunks[0],
            max_output_tokens=3000,
        )
        summary = response.output_text.strip()
    else:
        notes = []
        for index, chunk in enumerate(chunks, start=1):
            response = client.responses.create(
                model=settings.openai_model,
                instructions=(
                    "Buat catatan inti yang lengkap dan faktual dari bagian transkrip "
                    f"{index}/{len(chunks)}. Pertahankan istilah, angka, rumus, contoh, "
                    "dan hubungan sebab-akibat. Jangan membuat kesimpulan di luar bagian ini."
                ),
                input=chunk,
                max_output_tokens=1800,
            )
            notes.append(response.output_text.strip())

        final_response = client.responses.create(
            model=settings.openai_model,
            instructions=SYSTEM_PROMPT + (
                "\nGabungkan catatan dari beberapa bagian menjadi satu catatan kuliah "
                "yang koheren. Hilangkan duplikasi, tetapi jangan menghilangkan materi penting."
            ),
            input="\n\n".join(notes),
            max_output_tokens=4000,
        )
        summary = final_response.output_text.strip()

    return {
        "summary": summary,
        "bullet_points": [],
        "word_count": word_count,
        "provider": settings.openai_model,
    }
