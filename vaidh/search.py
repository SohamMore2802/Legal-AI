"""Sparse (BM25), dense (sentence embeddings) and hybrid (RRF) retrieval."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .config import ARTIFACTS, QUERIES_PATH, REFS_PATH
from .corpus import load_or_build_chunks

_local_dense = Path(__file__).resolve().parents[1] / "artifacts" / "models" / "all-MiniLM-L6-v2"
DENSE_MODEL = os.environ.get("VAIDH_DENSE_MODEL", str(_local_dense) if _local_dense.exists() else "sentence-transformers/all-MiniLM-L6-v2")

STOPWORDS = set("""a an the of to in on for and or is are was were be been being that this these those it its as by
with from at which who whom what when where how does do did not no if any under into than then there their they them
can could may might will would shall should about after before between such other more most only also""".split())


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if drop_stop:
        return [t for t in toks if t not in STOPWORDS and len(t) > 1]
    return toks


def passes_filters(chunk: dict, filters: dict | None) -> bool:
    f = filters or {}
    if f.get("court") and chunk.get("court") != f["court"]:
        return False
    if f.get("decision_date_to") and (not chunk.get("decision_date") or chunk["decision_date"] > f["decision_date_to"]):
        return False
    if f.get("document_type") and chunk.get("document_type") != f["document_type"]:
        return False
    if f.get("document_type_from_question"):
        pass
    if f.get("exclude_splits") and chunk.get("split") in f["exclude_splits"]:
        return False
    if f.get("document_ids") is not None and chunk["document_id"] not in f["document_ids"]:
        return False
    return True


def filters_from_query(q: dict) -> dict:
    return {"court": q.get("court"), "decision_date_to": q.get("decision_date_to"),
            "document_type": q.get("document_type")}


RRF_K = 60


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


class SearchEngine:
    def __init__(self, chunks: list[dict] | None = None):
        self.chunks = chunks or load_or_build_chunks()
        self.id_to_idx = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self._bm25 = None
        self._dense = None

    # ------------------------------------------------------------------ sparse
    @property
    def bm25(self):
        if self._bm25 is None:
            self._bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        return self._bm25

    def sparse_scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        if not q:
            return np.zeros(len(self.chunks))
        return np.asarray(self.bm25.get_scores(q), dtype=float)

    # ------------------------------------------------------------------ dense
    @property
    def dense(self):
        if self._dense is None:
            from sentence_transformers import SentenceTransformer

            key = hashlib.sha256(("||".join(c["chunk_id"] + c["text_sha256"] + str(len(c["text"])) for c in self.chunks)).encode()).hexdigest()[:12]
            cache = ARTIFACTS / f"embeddings_{key}.npy"
            model = SentenceTransformer(DENSE_MODEL, device="cpu")
            if cache.exists():
                emb = np.load(cache)
            else:
                texts = [c["text"] for c in self.chunks]
                emb = model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True,
                                   convert_to_numpy=True).astype(np.float32)
                np.save(cache, emb)
            self._dense = (model, emb)
        return self._dense

    def dense_scores(self, query: str) -> np.ndarray:
        model, emb = self.dense
        qv = model.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
        return emb @ qv.astype(np.float32)

    # ------------------------------------------------------------------ ranked lists
    def _mask(self, filters: dict | None) -> np.ndarray:
        return np.array([passes_filters(c, filters) for c in self.chunks], dtype=bool)

    @staticmethod
    def _top(scores: np.ndarray, mask: np.ndarray, k: int) -> list[tuple[int, float]]:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return []
        order = idx[np.argsort(-scores[idx], kind="stable")][:k]
        return [(int(i), float(scores[i])) for i in order]

    def search(self, query: str, method: str = "hybrid", filters: dict | None = None, k: int = 10) -> list[dict]:
        mask = self._mask(filters)
        scores = {}
        if method in ("sparse", "hybrid"):
            scores["sparse"] = self.sparse_scores(query)
        if method in ("dense", "hybrid"):
            scores["dense"] = self.dense_scores(query)
        n = int(mask.sum())
        pool = max(k, min(n, 100))
        if method == "hybrid":
            r1 = [self.chunks[i]["chunk_id"] for i, _ in self._top(scores["sparse"], mask, pool)]
            r2 = [self.chunks[i]["chunk_id"] for i, _ in self._top(scores["dense"], mask, pool)]
            fused = rrf([r1, r2])
            results = []
            for rank, (cid, s) in enumerate(fused[:k], start=1):
                c = self.chunks[self.id_to_idx[cid]]
                results.append(self._result(c, rank, s, method, scores, fused))
            return results
        top = self._top(scores[method], mask, k)
        return [self._result(self.chunks[i], rank, s, method, scores, None) for rank, (i, s) in enumerate(top, start=1)]

    def _result(self, c: dict, rank: int, score: float, method: str, scores: dict, fused) -> dict:
        out = dict(c)
        out.update({"rank": rank, "score": score, "method": method})
        for name, arr in scores.items():
            out[f"{name}_score"] = float(arr[self.id_to_idx[c["chunk_id"]]])
        if fused is not None:
            out["fused_rank"] = [cid for cid, _ in fused].index(c["chunk_id"]) + 1
        return out


# ---------------------------------------------------------------------- evaluation
def load_queries() -> list[dict]:
    return [json.loads(l) for l in open(QUERIES_PATH, encoding="utf-8") if l.strip()]


def load_references() -> dict[str, list[dict]]:
    out = {}
    for l in open(REFS_PATH, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            out[r["query_id"]] = r["relevant_passages"]
    return out


def is_relevant(chunk: dict, passage: dict) -> bool:
    if chunk["document_id"] != passage["document_id"]:
        return False
    a = max(chunk["offset_start"], passage["offset_start"])
    b = min(chunk["offset_end"], passage["offset_end"])
    overlap = max(0, b - a)
    ref_len = max(1, passage["offset_end"] - passage["offset_start"])
    return overlap >= min(100, 0.25 * ref_len)


def score_run(results: list[dict], passages: list[dict], cutoff: int = 5) -> dict:
    """Recall@5 = fraction of reference passages covered in top-5.
    MRR@5 = reciprocal rank of the first relevant result (0 if none in top-5)."""
    top = results[:cutoff]
    covered = sum(1 for p in passages if any(is_relevant(r, p) for r in top))
    first = next((r["rank"] for r in top if any(is_relevant(r, p) for p in passages)), None)
    return {"recall@5": covered / max(1, len(passages)), "mrr@5": (1.0 / first) if first else 0.0,
            "first_relevant_rank": first, "covered": covered, "anchors": len(passages)}
