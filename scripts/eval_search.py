"""Evaluate sparse, dense and hybrid retrieval on Q01-Q10, plus graph toggle on 3 tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vaidh.answer import answer_from_results
from vaidh.config import ARTIFACTS
from vaidh.graph import build_graph, graph_expand
from vaidh.search import SearchEngine, filters_from_query, load_queries, load_references, score_run

GRAPH_TESTS = ["Q01", "Q07", "Q09"]


from vaidh.matters import petition_query


def main():
    engine = SearchEngine()
    qs, refs = load_queries(), load_references()
    report = {"per_query": {}, "summary": {}, "graph": {}}
    answer_q10 = {}
    for q in qs:
        qid = q["query_id"]
        query = petition_query(q["question"]) if q["query_id"] == "Q10" else q["question"]
        row = {"query": query, "input_type": q.get("input_type"), "filters": filters_from_query(q)}
        for method in ["sparse", "dense", "hybrid"]:
            res = engine.search(query, method, filters_from_query(q), k=10)
            s = score_run(res, refs[qid], 5)
            s["top5"] = [{"rank": r["rank"], "document_id": r["document_id"], "title": r.get("title"),
                          "offset_start": r["offset_start"], "offset_end": r["offset_end"],
                          "score": round(r["score"], 4)} for r in res[:5]]
            row[method] = s
            if method == "hybrid":
                top5 = engine.search(query, method, filters_from_query(q), k=5)
                answer_q10[method] = {
                    "question": query,
                    "answer": answer_from_results(q["question"], top5, max_sentences=4),
                    "ranking": [{"rank": r["rank"], "document_id": r["document_id"], "chunk_id": r["chunk_id"],
                                 "score": round(r["score"], 4), "passage": r["text"][:400]} for r in top5],
                }
        report["per_query"][qid] = row
    for method in ["sparse", "dense", "hybrid"]:
        r5 = [report["per_query"][q["query_id"]][method]["recall@5"] for q in qs]
        mrr = [report["per_query"][q["query_id"]][method]["mrr@5"] for q in qs]
        report["summary"][method] = {"macro_recall@5": float(np.mean(r5)), "macro_mrr@5": float(np.mean(mrr)),
                                     "recall@5_by_query": {q["query_id"]: round(report["per_query"][q["query_id"]][method]["recall@5"], 3) for q in qs},
                                     "mrr@5_by_query": {q["query_id"]: round(report["per_query"][q["query_id"]][method]["mrr@5"], 3) for q in qs}}
    # ---- graph off vs on, Hybrid fixed, same questions and filters
    graph = build_graph()
    for qid in GRAPH_TESTS:
        q = next(x for x in qs if x["query_id"] == qid)
        query = q["question"]
        base = engine.search(query, "hybrid", filters_from_query(q), k=10)
        base = base[:5]
        off = score_run(base, refs[qid], 5)
        # score for expansion: use full retrieval score as seed; re-rank linked records
        seeds = engine.search(query, "hybrid", filters_from_query(q), k=20)
        for r in seeds:
            r["score"] = 1.0 / (60 + r["rank"])
        on_results = graph_expand(engine, query, seeds, graph, k=5)
        on = score_run(on_results, refs[qid], 5)
        on["top5"] = [{"rank": r["rank"], "document_id": r["document_id"], "graph_edge": r.get("graph_edge")} for r in on_results]
        report["graph"][qid] = {"off": off, "on": on}
    # aggregated graph comparison on the three chosen tests
    off_r = np.mean([report["graph"][q]["off"]["recall@5"] for q in GRAPH_TESTS])
    on_r = np.mean([report["graph"][q]["on"]["recall@5"] for q in GRAPH_TESTS])
    off_m = np.mean([report["graph"][q]["off"]["mrr@5"] for q in GRAPH_TESTS])
    on_m = np.mean([report["graph"][q]["on"]["mrr@5"] for q in GRAPH_TESTS])
    report["graph"]["summary"] = {"tests": GRAPH_TESTS, "method": "hybrid", "graph_off_recall@5": float(off_r),
                                  "graph_on_recall@5": float(on_r), "graph_off_mrr@5": float(off_m),
                                  "graph_on_mrr@5": float(on_m), "n_nodes": graph["n_nodes"], "n_edges": graph["n_edges"]}
    (ARTIFACTS / "search_eval.json").write_text(json.dumps(report, indent=1))
    (ARTIFACTS / "q10_answers.json").write_text(json.dumps(answer_q10, indent=1))
    print(json.dumps({"summary": {k: {kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, float)} for k, v in report["summary"].items()},
                      "graph_summary": report["graph"]["summary"]}, indent=1))


if __name__ == "__main__":
    main()
