"""Task 1 checks: OCR CER, negation/amount preservation, entity P/R/F1, duplicates, failures."""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rapidfuzz.distance import Levenshtein

from vaidh.config import ARTIFACTS, DATA, RAW_PDFS_DIR, OCR_REF_PATH, MATTERS_DIR
from vaidh.extract import extract_entities, extract_pdf, find_duplicates, ocr_page, sha256_file
from vaidh.matters import matter_documents


def norm_ws(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.replace("।", "। ").replace("|", "।")
    return " ".join(s.split())


def cer(ref: str, hyp: str) -> float:
    return Levenshtein.distance(ref, hyp) / max(1, len(ref))


def prf(expected: list[tuple], got: list[tuple]) -> dict:
    exp, g = set(expected), set(got)
    tp = len(exp & g)
    p = tp / len(g) if g else 1.0
    r = tp / len(exp) if exp else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "n_expected": len(exp), "n_predicted": len(g),
            "missed": sorted(exp - g), "spurious": sorted(g - exp)}


def ent_set(text: str, types: tuple[str, ...]) -> set[tuple]:
    out = set()
    for e in extract_entities(text):
        if e["type"] not in types:
            continue
        if e["type"] == "amount":
            out.add((e["type"], e["value"]))
        else:
            out.add((e["type"], e["text"].strip().upper()))
    return out


def main():
    report = {"ocr": {}, "entities": {}, "duplicates": {}, "native_vs_ocr": {}, "failure": {}}
    # ---------------- OCR against authored reference text
    refs = [json.loads(l) for l in open(OCR_REF_PATH, encoding="utf-8") if l.strip()]
    for r in refs:
        pdf = DATA.parent / r["path"]
        lang = r["language"]
        hyp = ocr_page(pdf, 0, lang)
        ref_exact = r["reference_text"].strip()
        ref_ws = norm_ws(ref_exact)
        hyp_ws = norm_ws(hyp)
        ents = extract_entities(hyp)
        amounts_found = {e["value"] for e in ents if e["type"] == "amount"}
        refs_found = {e["text"] for e in ents if e["type"] == "reference"}
        neg_words = ["not", "नहीं"] if lang == "en" else ["नहीं"]
        neg_count = sum(hyp.count(w) for w in neg_words)
        report["ocr"][r["document_id"]] = {
            "language": lang, "cer_exact": cer(ref_exact, hyp), "cer_whitespace_normalised": cer(ref_ws, hyp_ws),
            "normalisation": "exact strip; whitespace-normalised collapses all whitespace and normalises danda spacing",
            "char_edits_ws": Levenshtein.distance(ref_ws, hyp_ws), "ref_chars_ws": len(ref_ws),
            "amounts_found": sorted(amounts_found), "amounts_expected": [80000, 480000],
            "amounts_preserved": amounts_found == {80000, 480000},
            "references_found": sorted(refs_found), "reference_expected": "OCR-2026-004",
            "reference_preserved": "OCR-2026-004" in refs_found,
            "negation_words": neg_count, "negation_preserved": neg_count >= (2 if lang == "en" else 2),
            "hypothesis_text": hyp, "reference_text": ref_exact,
        }
    # ---------------- entity extraction on checked sample (3 pages read by eye)
    checked = {}
    for r in refs:
        pdf = DATA.parent / r["path"]
        hyp = ocr_page(pdf, 0, r["language"])
        expected = [("amount", 80000), ("amount", 480000), ("reference", "OCR-2026-004")]
        checked[r["document_id"]] = (expected, sorted(ent_set(hyp, ("amount", "reference"))))
    petition_text = next(d for d in matter_documents("matter-a") if d["document_id"] == "matter-a-petition")["text"]
    exp_pet = [("amount", 480000), ("amount", 80000), ("amount", 400000),
               ("date", "12 FEBRUARY 2026"), ("date", "15 MARCH 2026"), ("date", "29 MARCH 2026"),
               ("reference", "PO-2026-17"), ("reference", "INV-2026-017"), ("reference", "A-CEDAR-741")]
    pet_got = sorted(ent_set(petition_text, ("amount", "reference", "date")))
    # normalise date extraction text to uppercase full form used in expected list
    pet_got_norm = []
    for t, v in pet_got:
        if t == "date":
            v = v.upper()
        pet_got_norm.append((t, v))
    checked["matter-a-petition"] = (exp_pet, sorted(set(pet_got_norm)))
    all_exp = [x for exp, _ in checked.values() for x in exp]
    all_got = [x for _, got in checked.values() for x in got]
    report["entities"] = {"sample_pages": len(checked), "per_page": {k: prf(v[0], v[1]) for k, v in checked.items()},
                          "overall": prf(all_exp, all_got),
                          "expected_basis": "checked by eye from the rendered pages; sample size 3 pages"}
    # ---------------- duplicates among raw PDFs
    dups = find_duplicates(sorted(RAW_PDFS_DIR.glob("*.pdf")))
    report["duplicates"] = {"files": len(dups), "duplicate_groups": [d for d in dups if d["reused"]],
                            "n_unique_bytes": len({d["sha256"] for d in dups}),
                            "rule": "sha256 bytes, then page-text hash"}
    # ---------------- native vs OCR on the Hindi statute page (broken font map)
    src_hi = RAW_PDFS_DIR / "statute_contract_source_hi.pdf"
    native_p2 = extract_pdf(src_hi)["pages"][1]["native_text"]
    ocr_p2 = ocr_page(src_hi, 1, "hi")
    known = ("अधिनियम", "संविदा", "करार", "धारा", "अनुच्छेद")
    report["native_vs_ocr"] = {
        "document": "statute_contract_source_hi.pdf page 2",
        "native_char_count": len(native_p2), "native_known_legal_words": sum(native_p2.count(w) for w in known),
        "ocr_char_count": len(ocr_p2), "ocr_known_legal_words": sum(ocr_p2.count(w) for w in known),
        "cer_native_vs_ocr": cer(norm_ws(native_p2), norm_ws(ocr_p2)),
        "native_excerpt": native_p2[:220], "ocr_excerpt": ocr_p2[:220],
        "decision": "native extraction is garbled (broken ToUnicode map); OCR is used for Devanagari pages",
    }
    en_p31 = extract_pdf(RAW_PDFS_DIR / "statute-contract_source_en.pdf")["pages"][30]
    report["native_vs_ocr"]["english_page31"] = {"method": en_p31["method"], "chars": len(en_p31["text"]),
                                                  "excerpt": en_p31["text"][:160].replace("\n", " ")}
    # ---------------- simulated failure: unreadable PDF
    bad = ARTIFACTS / "cache" / "corrupt_test.pdf"
    bad.write_bytes(b"this is not a pdf")
    try:
        extract_pdf(bad)
        report["failure"] = {"raised": False}
    except Exception as e:  # noqa: BLE001
        report["failure"] = {"raised": True, "error_type": type(e).__name__, "message": str(e)[:200],
                             "expected": "clear diagnostic that the PDF could not be opened"}
    bad.unlink(missing_ok=True)
    (ARTIFACTS / "extraction_eval.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({"ocr": {k: {kk: vv for kk, vv in v.items() if kk not in ("hypothesis_text", "reference_text")} for k, v in report["ocr"].items()},
                      "entities_overall": report["entities"]["overall"],
                      "duplicates": report["duplicates"]["duplicate_groups"],
                      "native_hi_words": report["native_vs_ocr"]["native_known_legal_words"],
                      "ocr_hi_words": report["native_vs_ocr"]["ocr_known_legal_words"],
                      "failure": report["failure"]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
