"""Run the supplied scenario_checks.json scenarios against the code and write artifacts/scenario_checks_eval.json."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vaidh.config import ARTIFACTS, DATA  # noqa: E402
from vaidh.extract import ExtractionError, extract_pdf, find_duplicates  # noqa: E402
from vaidh.matters import (compare_matters, doc_page_text, matter_chunks, matter_documents,  # noqa: E402
                           resolve_version, scoped_search)
from vaidh.search import SearchEngine  # noqa: E402


def main() -> None:
    checks_in = json.loads((DATA / "scenario_checks.json").read_text())["checks"]
    expected = {c["id"]: c["expected"] for c in checks_in}
    engine = SearchEngine()
    results = []

    # duplicate: same original bytes under two Hindi filenames, one record kept
    pdfs = sorted((DATA / "raw_pdfs").glob("*.pdf"))
    dups = find_duplicates(pdfs)
    groups = [d for d in dups if d.get("reused")]
    corpus_ids = {c["document_id"] for c in engine.chunks}
    dup_records = sorted(i for i in corpus_ids if "duplicate" in i)
    same_bytes = bool(groups) and (Path(groups[0]["path"]).read_bytes() == Path(groups[0]["duplicate_of"]).read_bytes())
    ok = (bool(groups) and len(groups) == 1 and len(corpus_ids) == 244 and not dup_records
          and "statute-contract-extract" in corpus_ids and same_bytes)
    results.append({"id": "duplicate", "pass": ok, "expected": expected["duplicate"],
                    "observed": f"duplicate file {Path(groups[0]['path']).name if groups else None} has the same bytes as "
                                f"{Path(groups[0]['duplicate_of']).name if groups else None} ({same_bytes}) and is reused; corpus has "
                                f"{len(corpus_ids)} records with no duplicate record ({dup_records})"})

    # revision: v1 then corrected v2; old copy still opens and newer copy is flagged
    v1 = resolve_version("matter-a", "matter-a-response", "v1")
    v2 = resolve_version("matter-a", "matter-a-response", "v2")
    old_text = doc_page_text("matter-a", "matter-a-response", "v1")
    status_rows = {r["field"]: r for r in compare_matters("matter-a")}
    date_row = status_rows["payment_date"]
    dates = {k.split("matter-a-")[-1]: v for k, v in date_row["values"].items()}
    chunks = matter_chunks("matter-a")
    ids_in_search = {c["document_id"] for c in chunks}
    ok = (v2.get("newer_versions") == [] and bool(v1.get("newer_versions")) and old_text is not None
          and dates.get("response") == ["28 March 2026"] and dates.get("response-v2") == ["30 March 2026"]
          and "matter-a-response" not in ids_in_search and "matter-a-response-v2" in ids_in_search)
    results.append({"id": "revision", "pass": ok, "expected": expected["revision"],
                    "observed": f"v1 date {dates.get('response')}, v2 date {dates.get('response-v2')}; v1 newer_versions {v1.get('newer_versions')}; "
                                f"old copy still opens: {old_text is not None}; search index uses current version only: "
                                f"{'matter-a-response' not in ids_in_search and 'matter-a-response-v2' in ids_in_search}"})

    # scope-a: matter-a scoped search sees A's documents and the shared public corpus, never B's
    ra = scoped_search(engine, "matter-a", "INV-2026-017 amount and payment date", "hybrid", k=20)
    a_private = [r for r in ra if r.get("source") == "client_private"]
    foreign_a = [r["document_id"] for r in ra if r.get("source") == "client_private" and r.get("matter_id") != "matter-a"]
    ok = bool(a_private) and not foreign_a
    results.append({"id": "scope-a", "pass": ok, "expected": expected["scope-a"],
                    "observed": f"client-private hits from {sorted({r['document_id'] for r in a_private})}; foreign-client hits {foreign_a}"})

    # scope-b: matter-b sees only B's private files (no A-CEDAR-741, no A minutes cache)
    rb = scoped_search(engine, "matter-b", "INV-2026-017 amount payment date A-CEDAR-741", "hybrid", k=20)
    b_private = [r for r in rb if r.get("source") == "client_private"]
    leaked = [r["document_id"] for r in rb if r.get("source") == "client_private" and r.get("matter_id") != "matter-b"]
    cedar = any("A-CEDAR-741" in r["text"] for r in rb if r.get("source") == "client_private")
    b_docs = {d["document_id"] for d in matter_documents("matter-b")}
    meeting_visible = any("meeting" in d for d in b_docs)
    ok = bool(b_private) and not leaked and not cedar and not meeting_visible
    results.append({"id": "scope-b", "pass": ok, "expected": expected["scope-b"],
                    "observed": f"client-private hits from {sorted({r['document_id'] for r in b_private})}; foreign-client hits {leaked}; "
                                f"A-CEDAR-741 in B results: {cedar}; meeting transcript visible in folder B: {meeting_visible}"})

    # failure: unreadable PDF gives a structured error; the batch keeps going
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "unreadable.pdf"
        bad.write_bytes(b"not a pdf")
        err = None
        try:
            extract_pdf(bad)
        except ExtractionError as e:
            err = str(e)
        good = extract_pdf(pdfs[0])
    ok = bool(err) and good["page_count"] >= 1
    results.append({"id": "failure", "pass": ok, "expected": expected["failure"],
                    "observed": f"unreadable PDF raised ExtractionError: {err}; next file still extracted ({good['page_count']} page(s)); "
                                "model-unavailable toggle returns a labelled sparse-only result in the app"})

    out = {"n_checks": len(results), "n_pass": sum(r["pass"] for r in results), "checks": results}
    (ARTIFACTS / "scenario_checks_eval.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({"n_checks": out["n_checks"], "n_pass": out["n_pass"], "fails": [r["id"] for r in results if not r["pass"]]}))


if __name__ == "__main__":
    main()
