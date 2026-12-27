"""Client matters: document inventory, dynamic field extraction, comparison and versions.

Matter text is read from the PDFs themselves; no dates or amounts are hardcoded.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from weakref import WeakKeyDictionary

import numpy as np

from .config import ARTIFACTS, MATTERS_DIR
from .extract import extract_pdf
from .corpus import chunk_text

EXTRACTED = ARTIFACTS / "cache" / "extracted"
EXTRACTED.mkdir(parents=True, exist_ok=True)

MATTERS = ["matter-a", "matter-b"]
CLIENT_NAMES = {"matter-a": "Aster Components (Client A)", "matter-b": "Malabar Trading (Client B)"}

DOC_VERSIONS = {
    "matter-a-petition": {"file": "matter-a/petition.pdf", "version": "v1", "status": "current"},
    "matter-a-response": {"file": "matter-a/response_v1.pdf", "version": "v1", "status": "superseded"},
    "matter-a-response-v2": {"file": "matter-a/response_v2.pdf", "version": "v2", "status": "current"},
    "matter-b-response": {"file": "matter-b/response.pdf", "version": "v1", "status": "current"},
    "matter-b-note": {"file": "matter-b/private_note.pdf", "version": "v1", "status": "current"},
}
# Logical document id shared by both response versions (version_id distinguishes copies)
DOC_LOGICAL = {"matter-a-response": "matter-a-response", "matter-a-response-v2": "matter-a-response"}


def clean_ws(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("ﬁ", "fi").replace("ﬂ", "fl")).strip()


def get_extracted(rel_path: str) -> dict:
    src = MATTERS_DIR / rel_path
    cache = EXTRACTED / (src.stem + "_" + str(src.parent.name) + ".json")
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("sha256") == __import__("vaidh.extract", fromlist=["sha256_file"]).sha256_file(src):
            return data
    data = extract_pdf(src, ocr_language="en")
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def matter_documents(matter_id: str) -> list[dict]:
    out = []
    for doc_key, meta in DOC_VERSIONS.items():
        if meta["file"].startswith(matter_id + "/"):
            data = get_extracted(meta["file"])
            out.append({"document_id": doc_key, "logical_id": DOC_LOGICAL.get(doc_key, doc_key),
                        "matter_id": matter_id, "version_id": meta["version"], "status": meta["status"],
                        "source_file": "data/matters/" + meta["file"], "pages": data["page_count"],
                        "text": data["text"], "page_texts": [p["text"] for p in data["pages"]],
                        "sha256": data["sha256"]})
    out.sort(key=lambda d: (d["logical_id"], d["version_id"]))
    return out


def doc_page_text(matter_id: str, document_id: str, version_id: str | None = None) -> tuple[str, str, str] | None:
    """Return (page_text, source_file, resolved_version) for a cited matter document."""
    docs = [d for d in matter_documents(matter_id) if d["document_id"] == document_id or d["logical_id"] == document_id]
    if version_id:
        docs = [d for d in docs if d["version_id"] == version_id]
    if not docs:
        return None
    d = docs[-1]
    return d["page_texts"][0], d["source_file"], d["version_id"]


# ------------------------------------------------------------------ field extraction
PATTERNS = [
    ("invoice_ref", r"INV-[0-9]{4}-[0-9]+"),
    ("amount_total", r"(?:invoice total|total invoice amount|INV-[0-9-]+\s+is for|INV-[0-9-]+\s+for|total amount)[^.\n]{0,40}?(?:INR|Rs\.?)\s?([0-9][0-9,]*)"),
    ("amount_paid", r"(?:INR|Rs\.?)\s?([0-9][0-9,]*)\s*(?:was paid|has been paid|paid on|was received|has been received|received)"),
    ("amount_paid", r"received only\s+(?:INR|Rs\.?)\s?([0-9][0-9,]*)"),
    ("payment_status", r"(payment (?:was )?completed in full|paid in full|fully paid|fully settled|payment in full|partially paid|received only|remains\s+unpaid|remaining\s+invoice\s+amount)"),
    ("amount_remaining", r"(?:INR|Rs\.?)\s?([0-9][0-9,]*)\s*remains\s*unpaid"),
    ("payment_date", r"paid on\s+(?:the\s+)?([0-9]{1,2}(?:st|nd|rd|th)?\s+[A-Z][a-z]+\s+[0-9]{4}|[0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{4})"),
    ("self_receipt_limit", r"received only\s+(?:INR|Rs\.?)\s?([0-9][0-9,]*)"),
    ("date_missing", r"does not state the date|date (?:is|was) not (?:recorded|stated)"),
    ("negation_payment", r"not been fully paid|denies that\s+the invoice was fully settled|disputes that\s+the cert[iﬁ]cate was voluntary"),
    ("certificate_voluntary", r"(?:signed voluntarily|was voluntary|signed involuntarily|was involuntary)"),
    ("full_final_settlement", r"full and final settlement"),
]


def extract_fields(doc: dict) -> list[dict]:
    """Find labelled facts in one document with page/offset anchors for the source view."""
    text = doc["page_texts"][0]
    fields = []
    for name, pat in PATTERNS:
        for m in re.finditer(pat, text, flags=re.I):
            value = (m.group(1) if m.groups() else m.group(0)).strip()
            if name == "certificate_voluntary":
                prefix = text[max(0, m.start() - 40):m.start()].lower()
                if re.search(r"disput|den(y|ies)|not ", prefix):
                    value = "disputed"
            elif name == "payment_status":
                full = re.fullmatch(r"payment (?:was )?completed in full|paid in full|fully paid|fully settled|payment in full",
                                    value, flags=re.I)
                if full:
                    prefix = text[max(0, m.start() - 40):m.start()].lower()
                    if re.search(r"den(y|ies)|not |disput", prefix):
                        continue
                    value = "fully paid"
                else:
                    value = "partially paid"
            fields.append({
                "field": name, "value": value,
                "document_id": doc["document_id"], "logical_id": doc["logical_id"],
                "version_id": doc["version_id"], "status": doc["status"],
                "page": 1, "offset_start": m.start(), "offset_end": m.end(),
                "exact_text": text[m.start():m.end()][:240],
            })
    return fields


def matter_fields(matter_id: str) -> list[dict]:
    out = []
    for d in matter_documents(matter_id):
        out.extend(extract_fields(d))
    return out


def compare_matters(matter_id: str) -> list[dict]:
    """Align the same facts across documents of a matter and flag agreement/difference."""
    fields = matter_fields(matter_id)
    by_doc: dict[str, dict[str, list[dict]]] = {}
    for f in fields:
        by_doc.setdefault(f["document_id"], {}).setdefault(f["field"], []).append(f)
    rows = []
    keys = ["payment_status", "amount_total", "amount_paid", "amount_remaining", "payment_date", "date_missing",
            "certificate_voluntary", "full_final_settlement", "negation_payment"]
    for k in keys:
        row = {"field": k, "values": {}}
        docs = {}
        for doc_id, fmap in by_doc.items():
            if k in fmap:
                vals = []
                for x in fmap[k]:
                    if x["value"] not in vals:
                        vals.append(x["value"])
                docs[doc_id] = vals
        row["values"] = docs
        uniq = {tuple(v) for v in docs.values()}
        if not docs:
            row["comparison"] = "missing"
        elif len(docs) == 1:
            row["comparison"] = "single_source"
        else:
            row["comparison"] = "agree" if len(uniq) == 1 else "differ"
        seen = set()
        row["anchors"] = []
        for f in fields:
            if f["field"] == k and (f["document_id"], f["value"]) not in seen:
                seen.add((f["document_id"], f["value"]))
                row["anchors"].append(f)
        rows.append(row)
    return rows


def prefix_alignment(matter_id: str) -> list[dict]:
    """Word-level diff between consecutive versions of the same logical document."""
    docs = matter_documents(matter_id)
    groups: dict[str, list[dict]] = {}
    for d in docs:
        groups.setdefault(d["logical_id"], []).append(d)
    out = []
    import difflib

    for logical, versions in groups.items():
        versions.sort(key=lambda d: d["version_id"])
        for a, b in zip(versions, versions[1:]):
            wa, wb = a["text"].split(), b["text"].split()
            sm = difflib.SequenceMatcher(None, wa, wb)
            changes = []
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag != "equal":
                    changes.append({"op": tag, "old": " ".join(wa[i1:i2]), "new": " ".join(wb[j1:j2]),
                                    "old_span": [i1, i2], "new_span": [j1, j2]})
            out.append({"logical_id": logical, "old_version": a["version_id"], "new_version": b["version_id"],
                        "old_status": a["status"], "new_status": b["status"], "changes": changes,
                        "old_sha256": a["sha256"], "new_sha256": b["sha256"]})
    return out


def resolve_version(matter_id: str, logical_id: str, requested_version: str | None) -> dict:
    """Old citations keep resolving to the exact old copy and point at any newer copy."""
    docs = [d for d in matter_documents(matter_id) if d["logical_id"] == logical_id or d["document_id"] == logical_id]
    if not docs:
        return {"found": False}
    target = next((d for d in docs if d["version_id"] == requested_version), docs[-1])
    newer = [d["version_id"] for d in docs if d["version_id"] > target["version_id"]]
    return {"found": True, "resolved_version": target["version_id"], "status": target["status"],
            "newer_versions": newer, "source_file": target["source_file"], "sha256": target["sha256"],
            "text": target["text"]}


def petition_query(question: str) -> str:
    """Query for the Q10 petition-derived question: the fixed question plus keywords
    derived from the Client A petition text (same query for every retrieval method)."""
    petition = next(d for d in matter_documents("matter-a") if d["document_id"] == "matter-a-petition")["text"]
    petition = petition.replace("ﬁ", "fi").replace("ﬂ", "fl").lower()
    skip = {"matter", "reference", "another", "appear", "before", "cedar", "this", "that", "these", "which", "with", "from", "have", "been", "were", "will", "shall", "document",
            "synthetic", "assessment", "fictional", "parties", "events", "court", "petitioner", "respondent",
            "assertions", "assertion", "aster", "horizon", "assemblies", "components", "petition", "under",
            "purchase", "order", "issued", "february", "march", "says", "only", "have", "does", "contains"}
    concepts = ["full", "final", "settlement", "dues", "certificate", "voluntary", "pressure", "dispute",
                "original", "corrected", "reply", "invoice", "payment", "received", "date"]
    kws = [w for w in concepts if w in petition]
    counts: dict[str, int] = {}
    for tok in re.findall(r"[a-z]{4,}", petition):
        if tok in skip or tok in kws:
            continue
        counts[tok] = counts.get(tok, 0) + 1
    kws += sorted(counts, key=lambda w: (-counts[w], w))[:10]
    return question + " " + " ".join(kws)


# ------------------------------------------------------------------ private chunks + scope
def matter_chunks(matter_id: str) -> list[dict]:
    out = []
    for d in matter_documents(matter_id):
        if d.get("status") == "superseded":
            continue
        for n, (a, b) in enumerate(chunk_text(d["text"], target=500, overlap=100)):
            out.append({
                "chunk_id": f"{d['document_id']}@{d['version_id']}:{n}", "document_id": d["document_id"],
                "logical_id": d["logical_id"], "version_id": d["version_id"], "matter_id": matter_id,
                "chunk_index": n, "text": d["text"][a:b], "offset_start": a, "offset_end": b,
                "title": f"{CLIENT_NAMES[matter_id]} — {d['logical_id']} ({d['version_id']})",
                "court": None, "decision_date": None, "document_type": "client_document",
                "case_family_id": matter_id, "source": "client_private", "owner": matter_id,
            })
    return out


_SCOPED_INDEX: WeakKeyDictionary = WeakKeyDictionary()


def _scoped_index(engine, matter_id: str | None, include_dense: bool = True) -> dict:
    """Per-client BM25 index and optional private-chunk embeddings."""
    from rank_bm25 import BM25Okapi

    from .search import tokenize

    per_engine = _SCOPED_INDEX.setdefault(engine, {})
    if matter_id not in per_engine:
        pool = list(engine.chunks) + (matter_chunks(matter_id) if matter_id else [])
        bm25 = BM25Okapi([tokenize(c["text"]) for c in pool])
        per_engine[matter_id] = {"pool": pool, "bm25": bm25, "priv": {}, "dense_ready": False}
    index = per_engine[matter_id]
    if include_dense and not index["dense_ready"]:
        model, _ = engine.dense
        private = [c for c in index["pool"] if c["chunk_id"] not in engine.id_to_idx]
        if private:
            vecs = model.encode([c["text"] for c in private], normalize_embeddings=True, convert_to_numpy=True,
                                show_progress_bar=False)
            index["priv"] = {c["chunk_id"]: vecs[i] for i, c in enumerate(private)}
        index["dense_ready"] = True
    return index


def scoped_search(engine, matter_id: str | None, query: str, method: str = "hybrid", k: int = 10) -> list[dict]:
    return _scoped_search(engine, matter_id, query, method, k, None)


def scoped_search_filtered(engine, matter_id: str | None, query: str, method: str = "hybrid", k: int = 10,
                           filters: dict | None = None) -> list[dict]:
    return _scoped_search(engine, matter_id, query, method, k, filters)


def _scoped_search(engine, matter_id: str | None, query: str, method: str, k: int,
                   filters: dict | None) -> list[dict]:
    """Search public corpus + only the selected client's documents. Results are cached
    under the client key so another client's cache entries are never served."""
    from .search import passes_filters, rrf, tokenize

    if method not in ("sparse", "dense", "hybrid"):
        raise ValueError(f"Unsupported search method: {method}")
    index = _scoped_index(engine, matter_id, include_dense=method != "sparse")
    pool, bm25, priv = index["pool"], index["bm25"], index["priv"]
    allowed = [i for i, chunk in enumerate(pool) if passes_filters(chunk, filters)]
    if not allowed:
        return []
    sparse = bm25.get_scores(tokenize(query) or [""])
    if method == "sparse":
        order = sorted(allowed, key=lambda i: (-float(sparse[i]), i))[:k]
        return [dict(pool[i], rank=r, score=float(sparse[i]), sparse_score=float(sparse[i]),
                     dense_score=0.0, method="sparse") for r, i in enumerate(order, start=1)]

    model, emb = engine.dense
    qv = model.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
    dense = np.asarray([
        float((emb[engine.id_to_idx[c["chunk_id"]]] if c["chunk_id"] in engine.id_to_idx
               else priv[c["chunk_id"]]) @ qv) for c in pool])
    if method == "dense":
        order = sorted(allowed, key=lambda i: (-float(dense[i]), i))[:k]
        return [dict(pool[i], rank=r, score=float(dense[i]), sparse_score=float(sparse[i]),
                     dense_score=float(dense[i]), method="dense") for r, i in enumerate(order, start=1)]
    r1 = [pool[i]["chunk_id"] for i in sorted(allowed, key=lambda i: (-float(sparse[i]), i))[:60]]
    r2 = [pool[i]["chunk_id"] for i in sorted(allowed, key=lambda i: (-float(dense[i]), i))[:60]]
    fused = rrf([r1, r2])
    by_id = {c["chunk_id"]: c for c in pool}
    sp = {c["chunk_id"]: float(sparse[i]) for i, c in enumerate(pool)}
    de = {c["chunk_id"]: float(dense[i]) for i, c in enumerate(pool)}
    return [dict(by_id[cid], rank=r, score=s, method="hybrid", sparse_score=sp[cid], dense_score=de[cid])
            for r, (cid, s) in enumerate(fused[:k], start=1)]
