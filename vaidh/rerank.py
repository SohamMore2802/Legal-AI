"""Lightweight learned reranker over retrieval candidates (question + passage features)."""
from __future__ import annotations

import json
import math
import re

import numpy as np

from .config import ARTIFACTS
from .search import tokenize

DENSE_MODEL_FEATURE = "dense_score"


def _idf_weights(engine):
    # approximate IDF from document frequency of chunk terms
    cache = getattr(engine, "_idf_cache", None)
    if cache is not None:
        return cache
    from collections import Counter

    df = Counter()
    for c in engine.chunks:
        df.update(set(tokenize(c["text"])))
    n = len(engine.chunks)
    idf = {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}
    engine._idf_cache = idf
    return idf


def featurize(question: str, chunk: dict, engine, precomputed: dict | None = None) -> dict:
    q_toks = tokenize(question)
    q_set = set(q_toks)
    text = chunk["text"]
    c_toks = tokenize(text)
    c_set = set(c_toks)
    idf = _idf_weights(engine)
    total_idf = sum(idf.get(t, 1.0) for t in q_set) or 1.0
    covered = sum(idf.get(t, 1.0) for t in q_set & c_set)
    q_bigrams = set(zip(q_toks, q_toks[1:]))
    c_bigrams = set(zip(c_toks, c_toks[1:]))
    q_nums = set(re.findall(r"\b\d+\b", question))
    c_nums = set(re.findall(r"\b\d+\b", text))
    title_toks = set(tokenize(chunk.get("title") or ""))
    # best sentence overlap
    sents = [s for s in re.split(r"(?<=[.!?।])\s+|\n+", text) if s.strip()]
    best_sent = 0.0
    for s in sents:
        st = set(tokenize(s))
        if st:
            best_sent = max(best_sent, len(q_set & st) / (len(q_set | st) or 1))
    if precomputed is not None:
        bm25 = precomputed.get("bm25", 0.0)
        dense = precomputed.get("dense", 0.0)
    else:
        idx = engine.id_to_idx.get(chunk.get("chunk_id"))
        bm25 = float(engine.sparse_scores(question)[idx]) if idx is not None else 0.0
        dense = float(_query_dense(engine, question) @ engine.dense[1][idx]) if idx is not None else 0.0
    feats = {
        "bm25": bm25 / (1.0 + abs(bm25)),
        "bm25_log": math.log1p(max(0.0, bm25)),
        "dense_score": dense,
        "idf_coverage": covered / total_idf,
        "query_term_coverage": len(q_set & c_set) / (len(q_set) or 1),
        "bigram_overlap": len(q_bigrams & c_bigrams) / (len(q_bigrams) or 1),
        "title_overlap": len(q_set & title_toks) / (len(q_set) or 1),
        "best_sentence_jaccard": best_sent,
        "number_overlap": len(q_nums & c_nums) / (len(q_nums) or 1) if q_nums else 0.0,
        "passage_length": len(c_toks) / 200.0,
        "is_statute": 1.0 if chunk.get("document_type") == "statutory_extract" else 0.0,
        "legal_density": sum(1 for t in c_toks if t in {"section", "act", "court", "held", "contract", "agreement", "compensation", "breach", "arbitration", "section"}) / (len(c_toks) or 1),
    }
    return feats


FEATURE_ORDER_FULL = [
    "bm25", "bm25_log", "dense_score", "idf_coverage", "query_term_coverage", "bigram_overlap",
    "title_overlap", "best_sentence_jaccard", "number_overlap", "passage_length", "is_statute", "legal_density",
]
FEATURE_ORDER_SPARSE_ONLY = [f for f in FEATURE_ORDER_FULL if f != DENSE_MODEL_FEATURE]


def _query_dense(engine, question: str) -> np.ndarray:
    cache = getattr(engine, "_q_dense_cache", None)
    if cache is None:
        cache = {}
        engine._q_dense_cache = cache
    if question not in cache:
        model, _ = engine.dense
        cache[question] = model.encode([question], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
    return cache[question]


def build_matrix(pairs: list[dict], engine, feature_order: list[str], precomputed: dict | None = None) -> np.ndarray:
    rows = []
    emb = engine.dense[1]
    for p in pairs:
        pre = (precomputed or {}).get(p["pair_id"])
        if pre is None:
            idx = engine.id_to_idx.get(p["passage"].get("chunk_id"))
            sp_cache = getattr(engine, "_q_sparse_cache", None)
            if sp_cache is None:
                sp_cache = {}
                engine._q_sparse_cache = sp_cache
            if p["question"] not in sp_cache:
                sp_cache[p["question"]] = engine.sparse_scores(p["question"])
            pre = {"bm25": float(sp_cache[p["question"]][idx]) if idx is not None else 0.0,
                   "dense": float(_query_dense(engine, p["question"]) @ emb[idx]) if idx is not None else 0.0}
        f = featurize(p["question"], p["passage"], engine, pre)
        rows.append([f[k] for k in feature_order])
    return np.asarray(rows, dtype=float)


class Reranker:
    def __init__(self, name: str, feature_order: list[str], model=None, scaler=None, meta: dict | None = None):
        self.name = name
        self.feature_order = feature_order
        self.model = model
        self.scaler = scaler
        self.meta = meta or {}

    @classmethod
    def fit(cls, name: str, pairs: list[dict], engine, feature_order: list[str], C: float = 1.0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X = build_matrix(pairs, engine, feature_order)
        y = np.array([p["label"] for p in pairs])
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
        pipe.fit(X, y)
        return cls(name, feature_order, pipe, None, {"C": C, "n_train_pairs": len(pairs), "n_features": len(feature_order)})

    def score_pair(self, question: str, chunk: dict, engine, precomputed: dict | None = None) -> float:
        f = featurize(question, chunk, engine, precomputed)
        x = np.array([[f[k] for k in self.feature_order]])
        return float(self.model.predict_proba(x)[0, 1])

    def rerank(self, question: str, candidates: list[dict], engine, top_k: int | None = None) -> list[dict]:
        scored = []
        for c in candidates:
            pre = {"bm25": c.get("sparse_score", 0.0), "dense": c.get("dense_score", 0.0)}
            s = self.score_pair(question, c, engine, pre)
            scored.append(dict(c, rerank_score=s))
        scored.sort(key=lambda c: (-c["rerank_score"], c["rank"]))
        for i, c in enumerate(scored, start=1):
            c["rerank_rank"] = i
        return scored[:top_k] if top_k else scored

    def coefficients(self) -> dict:
        lr = self.model.named_steps["logisticregression"]
        return dict(zip(self.feature_order, [float(x) for x in lr.coef_[0]]))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        import pickle

        with open(path, "wb") as f:
            pickle.dump({"name": self.name, "feature_order": self.feature_order, "model": self.model, "meta": self.meta}, f)

    @classmethod
    def load(cls, path):
        import pickle

        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["name"], d["feature_order"], d["model"], None, d["meta"])
