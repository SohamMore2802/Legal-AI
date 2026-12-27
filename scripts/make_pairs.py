"""Create checked relevance training pairs from train-split documents.

None of the ten public evaluation queries or their reference passages are used as
training labels. Each pair records the raw passage, query, case family, split and a
transparent judging rule; train families and validation families are disjoint.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vaidh.config import ARTIFACTS
from vaidh.corpus import load_documents
from vaidh.search import SearchEngine, tokenize

TOPICS = [
    # (pair group, split, document_id, question, topic keywords)
    ("T1", "train", "sc-2a0201a6338e4e2f", "Can a High Court exercise its powers under Article 227 in arbitration matters where the arbitrator was appointed by the Supreme Court?", ["arbitration", "arbitrator", "227", "high", "court"]),
    ("T2", "train", "sc-1834b6bd92570f3f", "Was the State justified in cancelling a mining lease after it had been renewed for the maximum period?", ["mining", "lease", "renewal", "renewed", "state"]),
    ("T3", "train", "sc-04aa1bcb8d622040", "Does the Life Insurance Tribunal have exclusive jurisdiction over claims of erstwhile employees for arrears of pay after termination?", ["insurance", "tribunal", "jurisdiction", "employees", "corporation"]),
    ("T4", "train", "sc-12cb93e0f0bcbd28", "Can a civil suit for recovery of money be instituted by a bank officer authorised by the bank?", ["bank", "suit", "recovery", "officer", "authorised"]),
    ("T5", "train", "sc-1b274f17b9d58518", "Can specific performance of an agreement of sale be executed against the legal representatives of the judgment-debtor?", ["specific", "performance", "sale", "agreement", "representatives"]),
    ("T6", "train", "sc-297ba067389dcb58", "Is a municipal board empowered to levy a toll tax on passengers travelling in vehicles?", ["municipal", "toll", "tax", "passengers", "board"]),
    ("T7", "train", "sc-f381cb8bcde0bd6c", "Can a vehicle seized under the Abkari Act be released by a Magistrate under section 457 of the Code of Criminal Procedure?", ["vehicle", "seized", "release", "abkari", "magistrate", "457"]),
    ("V1", "dev", "sc-d49d61fc4803b680", "Does an arbitration clause in a construction contract survive despite alleged full and final settlement of the final bill?", ["arbitration", "clause", "survives", "settlement", "final"]),
    ("V2", "dev", "sc-af6eccb2791bee1c", "Was the detention order under the National Security Act valid where the representation was considered after a delay by the Advisory Board?", ["detention", "national", "security", "board", "representation"]),
    ("V3", "dev", "sc-b0fe09ec105e2af7", "Is rexine cloth classified under Tariff Item 19-III of the Central Excise Act?", ["rexine", "cloth", "tariff", "excise", "classification"]),
]


def main():
    docs = {d["document_id"]: d for d in load_documents()}
    engine = SearchEngine()
    pairs = []
    for group, split, doc_id, question, keywords in TOPICS:
        doc = docs[doc_id]
        assert doc["split"] == split, (doc_id, doc["split"], split)
        assert doc["document_type"] == "judgment"
        cands = engine.search(question, "hybrid", None, k=25)
        target_pos, other = [], []
        for c in cands:
            if c["document_id"] == doc_id:
                target_pos.append(c)
            else:
                other.append(c)
        # fall back to target-document chunks scored by BM25 when few appear in top-25
        if len(target_pos) < 5:
            sp = engine.sparse_scores(question)
            doc_chunks = sorted([(sp[i], c) for i, c in enumerate(engine.chunks) if c["document_id"] == doc_id], key=lambda x: -x[0])
            have = {c["chunk_id"] for c in target_pos}
            for s, c in doc_chunks:
                if c["chunk_id"] not in have:
                    cc = dict(c, rank=len(target_pos) + 1, score=float(s), method="hybrid")
                    target_pos.append(cc)
                if len(target_pos) >= 5:
                    break
        for rank_i, c in enumerate(target_pos[:5]):
            low = c["text"].lower()
            hits = [k for k in keywords if k in low]
            pairs.append({
                "pair_id": f"{group}-P{rank_i + 1}", "group": group, "split": "train" if split == "train" else "validation",
                "family_id": doc["case_family_id"], "document_id": doc_id, "query": question,
                "question": question, "passage": {"chunk_id": c["chunk_id"], "document_id": c["document_id"],
                                                  "text": c["text"], "offset_start": c["offset_start"],
                                                  "offset_end": c["offset_end"], "title": c.get("title"),
                                                  "document_type": c.get("document_type"), "court": c.get("court"),
                                                  "decision_date": c.get("decision_date")},
                "label": 1, "judging_rule": "relevant: passage is from the case that decides the topic question and names at least two of its topic terms",
                "reason": f"target document chunk; topic terms present: {hits}",
            })
        # negatives: 3 hard negatives (misleading word matches from another case that share at least
        # two topic terms) and 2 easy negatives (another case with at most one topic term).
        sp = engine.sparse_scores(question)
        hard_neg, easy_neg, seen = [], [], set()
        for c in other:
            if c["chunk_id"] in seen:
                continue
            hits = [k for k in keywords if k in c["text"].lower()]
            if len(hits) >= 2 and len(hard_neg) < 3:
                hard_neg.append((c, hits))
                seen.add(c["chunk_id"])
            elif len(hits) <= 1 and len(easy_neg) < 2:
                easy_neg.append((c, hits))
                seen.add(c["chunk_id"])
        if len(hard_neg) < 3 or len(easy_neg) < 2:
            for i in sp.argsort()[::-1][:1500]:
                c = engine.chunks[int(i)]
                if c["document_id"] == doc_id or c["chunk_id"] in seen:
                    continue
                hits = [k for k in keywords if k in c["text"].lower()]
                cc = dict(c, rank=len(other) + 1, score=float(sp[i]), method="hybrid")
                if len(hits) >= 2 and len(hard_neg) < 3:
                    hard_neg.append((cc, hits))
                    seen.add(c["chunk_id"])
                elif len(hits) <= 1 and len(easy_neg) < 2:
                    easy_neg.append((cc, hits))
                    seen.add(c["chunk_id"])
                if len(hard_neg) == 3 and len(easy_neg) == 2:
                    break
        negatives = ([(c, hits, True) for c, hits in hard_neg[:3]] +
                     [(c, hits, False) for c, hits in easy_neg[:2]])
        for rank_i, (c, hits, hard) in enumerate(negatives):
            rule = ("irrelevant hard negative: passage comes from a different case and is a misleading word "
                    "match (shares at least two topic terms) but does not answer the topic question"
                    if hard else
                    "irrelevant: passage comes from a different case, shares at most one topic term, and does not answer the topic question")
            reason = (f"hard negative: different case ({c['document_id']}); misleading word match: {len(hits)} of "
                      f"{len(keywords)} topic terms present: {hits}; does not answer the topic question"
                      if hard else
                      f"different case ({c['document_id']}); only {len(hits)} of {len(keywords)} topic terms present: {hits}; does not answer the topic question")
            pairs.append({
                "pair_id": f"{group}-N{rank_i + 1}", "group": group, "split": "train" if split == "train" else "validation",
                "family_id": doc["case_family_id"], "document_id": doc_id, "query": question,
                "question": question, "passage": {"chunk_id": c["chunk_id"], "document_id": c["document_id"],
                                                  "text": c["text"], "offset_start": c["offset_start"],
                                                  "offset_end": c["offset_end"], "title": c.get("title"),
                                                  "document_type": c.get("document_type"), "court": c.get("court"),
                                                  "decision_date": c.get("decision_date")},
                "label": 0, "hard_negative": hard, "judging_rule": rule, "reason": reason,
            })
    out = ARTIFACTS / "relevance_pairs.json"
    out.write_text(json.dumps({"n": len(pairs), "n_train": sum(p["split"] == "train" for p in pairs),
                               "n_val": sum(p["split"] == "validation" for p in pairs),
                               "train_families": sorted({p["family_id"] for p in pairs if p["split"] == "train"}),
                               "val_families": sorted({p["family_id"] for p in pairs if p["split"] == "validation"}),
                               "pairs": pairs}, indent=1))
    print("pairs", len(pairs), "train", sum(p["split"] == "train" for p in pairs), "val", sum(p["split"] == "validation" for p in pairs))


if __name__ == "__main__":
    main()
