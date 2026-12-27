"""Train two frozen reranker configurations, select on validation, evaluate on Q01-Q10."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from vaidh.config import ARTIFACTS, ARTIFACTS as A
from vaidh.rerank import FEATURE_ORDER_FULL, FEATURE_ORDER_SPARSE_ONLY, Reranker, build_matrix
from vaidh.search import SearchEngine, filters_from_query, load_queries, load_references, score_run


from vaidh.matters import petition_query


def build_eval_candidates(engine, qs, refs, method="hybrid", k_candidates=20):
    out = {}
    for q in qs:
        query = petition_query(q["question"]) if q["query_id"] == "Q10" else q["question"]
        res = engine.search(query, method, filters_from_query(q), k=k_candidates)
        out[q["query_id"]] = {"query": query, "candidates": res}
    return out


def main():
    engine = SearchEngine()
    d = json.loads((ARTIFACTS / "relevance_pairs.json").read_text())
    pairs = d["pairs"]
    train_pairs = [p for p in pairs if p["split"] == "train"]
    val_pairs = [p for p in pairs if p["split"] == "validation"]
    configs = {"reranker_A_full": FEATURE_ORDER_FULL, "reranker_B_sparse_only": FEATURE_ORDER_SPARSE_ONLY}
    models, val_report, coefficients = {}, {}, {}
    for name, order in configs.items():
        m = Reranker.fit(name, train_pairs, engine, order)
        models[name] = m
        prob = m.model.predict_proba(build_matrix(val_pairs, engine, order))[:, 1]
        pred = (prob >= 0.5).astype(int)
        ranking = _val_ranking(m, val_pairs, engine, val_pairs_groups(val_pairs))
        val_report[name] = {
            "n_val_pairs": len(val_pairs), "accuracy": float(accuracy_score([p["label"] for p in val_pairs], pred)),
            "f1": float(f1_score([p["label"] for p in val_pairs], pred)),
            "recall@3_per_question": ranking["recall@3"],
            "mrr@5_per_question": ranking["mrr@5"],
            "val_questions": sorted({p["group"] for p in val_pairs}),
            "val_families": sorted({p["family_id"] for p in val_pairs}),
        }
        coefficients[name] = m.coefficients()
    # Select preferred config on validation MRR@5 (ranking), then Recall@3 — not classification accuracy
    preferred = max(configs, key=lambda n: (val_report[n]["mrr@5_per_question"], val_report[n]["recall@3_per_question"]))
    qs, refs = load_queries(), load_references()
    cands = build_eval_candidates(engine, qs, refs, "hybrid", 20)
    ev = {}
    for q in qs:
        qid = q["query_id"]
        c = cands[qid]["candidates"]
        rows = {"candidate_pool@20_relevant": score_run(c, refs[qid], cutoff=20) if False else None,
                "corpus_only_relevant@5_in_pool": _coverage(c, refs[qid], 20)}
        base = engine.search(cands[qid]["query"], "hybrid", filters_from_query(q), k=5)
        rows["hybrid"] = score_run(base, refs[qid], 5)
        for name, m in models.items():
            rr = m.rerank(cands[qid]["query"], c, engine, top_k=5)
            for i, r in enumerate(rr, start=1):
                r["rank"] = i
            rows[name] = score_run(rr, refs[qid], 5)
        ev[qid] = rows
    summary = {}
    for method in ["hybrid", "reranker_A_full", "reranker_B_sparse_only"]:
        r5 = [ev[q["query_id"]][method]["recall@5"] for q in qs]
        mrr = [ev[q["query_id"]][method]["mrr@5"] for q in qs]
        summary[method] = {"macro_recall@5": float(np.mean(r5)), "macro_mrr@5": float(np.mean(mrr)),
                           "recall@5_macro_6_answered": float(np.mean(r5[:6])), "mrr@5_macro_6_answered": float(np.mean(mrr[:6]))}
    for name, m in models.items():
        m.save(ARTIFACTS / "models" / f"{name}.pkl")
    report = {"data": {"n_train_pairs": len(train_pairs), "n_val_pairs": len(val_pairs),
                       "train_questions": sorted({p["group"] for p in train_pairs}),
                       "train_families": sorted({p["family_id"] for p in train_pairs}),
                       "val_questions": sorted({p["group"] for p in val_pairs}),
                       "val_families": sorted({p["family_id"] for p in val_pairs})},
              "validation": val_report, "selected_config": preferred, "coefficients": coefficients,
              "eval_per_query": ev, "summary": summary}
    (ARTIFACTS / "reranker_eval.json").write_text(json.dumps(report, indent=1))
    (ARTIFACTS / "reranker_predictions.json").write_text(json.dumps(ev, indent=1))
    print(json.dumps({"selected": preferred, "summary": summary}, indent=1))


def val_pairs_groups(val_pairs):
    return sorted({p["group"] for p in val_pairs})


def _val_ranking(model, val_pairs, engine, groups):
    """Per-validation-question recall@3 and MRR@5: relevant passages ranked by the model among
    their question's pair pool."""
    hits, rr = [], []
    for g in groups:
        gp = [p for p in val_pairs if p["group"] == g]
        scored = sorted(gp, key=lambda p: -model.score_pair(p["question"], p["passage"], engine))
        top3 = scored[:3]
        rels = [p for p in gp if p["label"] == 1]
        hits.append(sum(any(t["pair_id"] == r["pair_id"] for t in top3) for r in rels) / len(rels))
        first = next((i for i, p in enumerate(scored[:5], start=1) if p["label"] == 1), None)
        rr.append(1.0 / first if first else 0.0)
    return {"recall@3": float(np.mean(hits)), "mrr@5": float(np.mean(rr))}


def _coverage(cands, passages, cutoff):
    from vaidh.search import is_relevant

    top = cands[:cutoff]
    covered = sum(1 for p in passages if any(is_relevant(r, p) for r in top))
    return {"covered": covered, "anchors": len(passages), "fraction": covered / max(1, len(passages))}


if __name__ == "__main__":
    main()
