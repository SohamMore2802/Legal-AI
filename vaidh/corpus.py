"""Corpus loading, sentence-aware chunking and metadata helpers."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .config import ARTIFACTS, CORPUS_PATH, SPLITS_PATH

CHUNK_TARGET = 620
CHUNK_OVERLAP = 140

_SENT_SPLIT = re.compile(r"(?<=[.!?।])\s+|\n+")


def load_documents() -> list[dict]:
    docs = [json.loads(l) for l in open(CORPUS_PATH, encoding="utf-8") if l.strip()]
    splits = {json.loads(l)["document_id"]: json.loads(l) for l in open(SPLITS_PATH, encoding="utf-8") if l.strip()}
    for d in docs:
        s = splits.get(d["document_id"], {})
        d["split"] = s.get("split", "unknown")
        d["case_family_id"] = s.get("case_family_id") or d.get("case_family_id")
    return docs


def _sentences(text: str) -> list[tuple[int, int]]:
    spans, pos = [], 0
    for m in _SENT_SPLIT.finditer(text):
        end = m.start()
        if end > pos:
            spans.append((pos, end))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return spans


def chunk_text(text: str, target: int = CHUNK_TARGET, overlap: int = CHUNK_OVERLAP) -> list[tuple[int, int]]:
    """Merge sentences into ~target-char windows, carrying one sentence of overlap."""
    sents = [s for s in _sentences(text) if text[s[0]:s[1]].strip()]
    chunks: list[tuple[int, int]] = []
    i, n = 0, len(sents)
    while i < n:
        start_i = i
        start = sents[i][0]
        while i + 1 < n and (sents[i + 1][1] - start) <= target:
            i += 1
        end = sents[i][1]
        if end - start > target * 1.6:
            for off in range(start, end, target - overlap):
                chunks.append((off, min(off + target, end)))
            i = start_i + 1
            continue
        chunks.append((start, end))
        if i + 1 >= n:
            break
        next_i = i
        while next_i - 1 > start_i and (sents[i][1] - sents[next_i - 1][0]) <= overlap:
            next_i -= 1
        i = next_i if next_i < i else i + 1
    # merge tiny trailing chunk
    if len(chunks) > 1 and chunks[-1][1] - chunks[-1][0] < 120:
        chunks[-2] = (chunks[-2][0], chunks[-1][1])
        chunks.pop()
    return chunks


def build_chunks(docs: list[dict] | None = None) -> list[dict]:
    docs = docs or load_documents()
    chunks = []
    for d in docs:
        text = d["text"]
        hash_src = hashlib.sha256(json.dumps([d["document_id"], text]).encode()).hexdigest()[:10]
        for n, (a, b) in enumerate(chunk_text(text)):
            chunks.append({
                "chunk_id": f"{d['document_id']}:{n}",
                "document_id": d["document_id"],
                "chunk_index": n,
                "text": text[a:b].strip(),
                "offset_start": a,
                "offset_end": b,
                "title": d.get("title"),
                "court": d.get("court"),
                "decision_date": d.get("decision_date"),
                "document_type": d.get("document_type"),
                "case_family_id": d.get("case_family_id"),
                "split": d.get("split"),
                "citations": d.get("citations"),
                "citation_text": (d.get("citations") or "") if isinstance(d.get("citations"), str) else "; ".join(d.get("citations") or []),
                "word_count": len(text[a:b].split()),
                "doc_word_count": d.get("word_count"),
                "text_sha256": d.get("text_sha256"),
                "source": "public_corpus",
            })
        del hash_src
    return chunks


def load_or_build_chunks() -> list[dict]:
    path = ARTIFACTS / "chunks.jsonl"
    if not path.exists():
        chunks = build_chunks()
        with open(path, "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        return chunks
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
