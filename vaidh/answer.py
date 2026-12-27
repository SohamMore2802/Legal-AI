"""Evidence-bound extractive answers: every sentence is quoted from a cited chunk."""
from __future__ import annotations

import re

from .search import RRF_K, tokenize


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?।])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 25]


def confidence_of(result: dict) -> float:
    """Confidence on one 0-1 scale: reranker probability as-is; RRF score relative to rank 1 in both lists."""
    if "rerank_score" in result:
        return float(result["rerank_score"] or 0.0)
    return min(1.0, float(result.get("score", 0.0) or 0.0) / (2.0 / (RRF_K + 1)))


def answer_from_results(question: str, results: list[dict], max_sentences: int = 4, min_score: float = 0.35) -> dict:
    """Deterministic extractive answer from the top retrieved passages.

    Returns an abstention when retrieval confidence is too low."""
    if not results:
        return {"status": "abstain", "answer": "No permitted source passage matched this question.",
                "citations": [], "confidence": 0.0}
    top = results[0]
    conf = confidence_of(top)
    if conf < min_score:
        return {"status": "abstain",
                "answer": ("The retrieved passages are a weak match for this question, so the supplied text is not "
                           "enough to answer it. Try rephrasing the question or widening the filters."),
                "citations": [], "confidence": conf}
    q = set(tokenize(question))
    cands = []
    for r in results[:3]:
        rank_bonus = 1.0 / (1 + 0.5 * (r.get("rank", 1) - 1))
        for s in split_sentences(r["text"]):
            toks = set(tokenize(s))
            if not toks:
                continue
            overlap = len(q & toks) / (len(q) or 1)
            cands.append((overlap * rank_bonus, s, r))
    cands.sort(key=lambda x: -x[0])
    picked, seen = [], set()
    for score, s, r in cands:
        if score <= 0:
            continue
        key = s.lower()[:70]
        if key in seen:
            continue
        seen.add(key)
        picked.append((score, s, r))
        if len(picked) >= max_sentences:
            break
    if not picked:
        return {"status": "abstain", "answer": "The retrieved passages do not contain a sentence that addresses the question.",
                "citations": [], "confidence": conf}
    sentences = []
    citations = []
    for _, s, r in picked:
        tag = f"[{r['document_id']} @ {r['offset_start']}-{r['offset_end']}]"
        sentences.append(f"{s} {tag}")
        citations.append({"document_id": r["document_id"], "title": r.get("title"), "offset_start": r["offset_start"],
                          "offset_end": r["offset_end"], "chunk_id": r["chunk_id"], "quote": s,
                          "source": r.get("source", "public_corpus"), "version_id": r.get("version_id")})
    return {"status": "answered", "answer": " ".join(sentences), "citations": citations,
            "confidence": conf, "basis": "extractive; sentences quoted from retrieved passages"}
