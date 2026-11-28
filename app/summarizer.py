import re
from collections import Counter


def summarize_transcript(transcript: str, max_sentences: int = 5) -> dict:
    cleaned = re.sub(r"\s+", " ", (transcript or "")).strip()
    if not cleaned:
        return {
            "summary": "Tidak ada teks transkrip yang dapat diringkas.",
            "bullet_points": [],
            "word_count": 0,
        }

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", cleaned)
        if len(s.strip().split()) >= 3
    ]
    if not sentences:
        sentences = [cleaned]

    words = re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", cleaned.lower())
    stopwords = {
        "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
        "adalah", "atau", "juga", "karena", "jadi", "kita", "saya", "anda", "mereka",
        "the", "and", "is", "are", "to", "of", "in", "for", "on", "with", "that", "this",
    }
    content_words = [w for w in words if w not in stopwords and len(w) > 2]
    freq = Counter(content_words)

    scored: list[tuple[float, int, str]] = []
    for idx, sent in enumerate(sentences):
        tokens = re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", sent.lower())
        if not tokens:
            continue
        score = sum(freq.get(t, 0) for t in tokens) / (len(tokens) ** 0.5)
        if idx == 0 or idx == len(sentences) - 1:
            score *= 1.15
        scored.append((score, idx, sent))

    top_items = sorted(scored, key=lambda x: x[0], reverse=True)[:max_sentences]
    top_items_chronological = sorted(top_items, key=lambda x: x[1])
    bullets = [item[2] for item in top_items_chronological]

    return {
        "summary": " ".join(bullets),
        "bullet_points": bullets,
        "word_count": len(words),
    }