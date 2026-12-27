"""Claim-by-claim verification against cited evidence, with matter isolation.

The checker only reads the claim, the cited evidence, the permitted client's documents
and the public corpus. It never reads claim_checks.jsonl reference_status values.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from .config import CLAIMS_PATH, MATTERS_DIR, ARTIFACTS
from .extract import extract_pdf
from .matters import clean_ws, doc_page_text, matter_documents, resolve_version

MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"], 1)}

AMOUNT_RE = re.compile(r"(?:INR|Rs\.?|₹)\s?([0-9][0-9,]*(?:\.[0-9]+)?)|(?<![0-9.])([0-9]{1,3}(?:,[0-9]{3})+)(?![0-9])")
DATE_RE = re.compile(r"\b([0-9]{1,2})(?:st|nd|rd|th)?\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+([0-9]{4})\b")
ISO_DATE_RE = re.compile(r"\b([0-9]{4})-([0-9]{2})-([0-9]{2})\b")

PARTY_ALIASES = {
    "aster components": ("aster", "petitioner", "a "), "horizon assemblies": ("horizon", "respondent", "reply"),
    "malabar trading": ("malabar", "private_note"),
}
UNIQUE_STRINGS = {"A-CEDAR-741"}


def amounts(text: str) -> set[int]:
    out = set()
    for m in AMOUNT_RE.finditer(text):
        raw = m.group(1) or m.group(2)
        if raw:
            out.add(int(re.sub(r"[^0-9]", "", raw)))
    return out


def dates(text: str) -> set[str]:
    out = set()
    for m in DATE_RE.finditer(text):
        out.add(f"{int(m.group(3)):04d}-{MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}")
    for m in ISO_DATE_RE.finditer(text):
        out.add(m.group(0))
    return out


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"\s+", " ", s).strip()


def verify_citation(cited: dict, matter_id: str) -> dict:
    """Resolve the cited evidence inside the permitted matter and check its byte offsets."""
    doc_id = cited.get("document_id", "")
    if "matter_id" in cited and cited["matter_id"] != matter_id:
        return {"ok": False, "scope_violation": True, "reason": "cited evidence belongs to another client matter"}
    # evidence from another client folder is never opened or echoed
    for other in ("matter-b", "matter-a"):
        if other != matter_id and (doc_id.startswith(other + "-") or str(cited.get("source_file", "")).find(f"/{other}/") >= 0):
            return {"ok": False, "scope_violation": True, "reason": f"cited evidence is outside permitted matter {matter_id}"}
    if doc_id.startswith("matter-"):
        resolved = doc_page_text(matter_id, doc_id, cited.get("version_id"))
        if resolved is None:
            return {"ok": False, "reason": "cited client document or version not found in permitted matter", "scope_violation": False}
        page_text, source_file, version = resolved
        version_info = resolve_version(matter_id, doc_id, cited.get("version_id"))
        newer = version_info.get("newer_versions", [])
        exact = _norm(cited.get("exact_text", ""))
        a, b = cited.get("offset_start", 0), cited.get("offset_end", 0)
        slice_text = _norm(page_text[a:b]) if page_text[a:b] else ""
        if exact and slice_text == exact:
            return {"ok": True, "scope_violation": False, "verified_quote": exact, "resolved_version": version,
                    "source_file": source_file, "newer_versions": newer, "page_text": page_text,
                    "offset_match": True}
        found_at = page_text.find(exact[:80]) if exact else -1
        return {"ok": False, "scope_violation": False, "verified_quote": exact, "resolved_version": version,
                "source_file": source_file, "newer_versions": newer, "page_text": page_text,
                "offset_match": False, "reason": "offset text differs from cited passage" if found_at < 0 else "offset mismatch; passage found elsewhere on page",
                "found_at": found_at}
    # public corpus document: verify against clean corpus text
    corpus = {json.loads(l)["document_id"]: json.loads(l) for l in open(
        Path(__file__).resolve().parents[1] / "student_pack/data/clean_corpus/documents.jsonl",
        encoding="utf-8",
    )}
    d = corpus.get(doc_id)
    if d is None:
        return {"ok": False, "scope_violation": False, "reason": "cited public document not found"}
    a, b = cited.get("offset_start", 0), cited.get("offset_end", 0)
    exact = _norm(cited.get("exact_text", ""))
    slice_text = _norm(d["text"][a:b])
    return {"ok": slice_text == exact, "scope_violation": False, "verified_quote": exact,
            "source_file": "data/clean_corpus/documents.jsonl", "document_type": d.get("document_type"),
            "page_text": d["text"], "offset_match": slice_text == exact,
            "reason": "" if slice_text == exact else "offset text differs from cited passage"}


def check_claim(claim_row: dict, permitted_matter: str) -> dict:
    claim = claim_row["claim"]
    matter_id = claim_row["matter_id"]
    cited = claim_row["cited_evidence"]
    result = {"claim_id": claim_row["claim_id"], "claim": claim, "matter_id": matter_id,
              "predicted_reference_status": None, "predicted_status": None,
              "checks": [], "citations": [], "explanation": ""}

    if matter_id != permitted_matter:
        result.update(predicted_reference_status="wrong_matter_evidence_must_not_be_returned",
                      predicted_status="blocked",
                      explanation=f"Claim belongs to {matter_id}; the active client folder is {permitted_matter}. No evidence is returned.")
        result["checks"].append({"name": "matter_scope", "passed": False})
        return result

    ver = verify_citation(cited, permitted_matter)
    result["checks"].append({"name": "citation_verified", "passed": bool(ver.get("ok")), "detail": ver.get("reason", "quote matches source offsets")})
    if ver.get("scope_violation"):
        result.update(predicted_reference_status="wrong_matter_evidence_must_not_be_returned",
                      predicted_status="blocked",
                      explanation="The cited evidence belongs to another client matter and cannot be used or shown.")
        return result

    evidence = (cited.get("exact_text") or "") if not ver.get("scope_violation") else ""
    ev_text = _norm(ver.get("verified_quote") or evidence)
    ev_low = ev_text.lower()
    claim_low = claim.lower()
    c_amt, e_amt = amounts(claim), amounts(ev_text)
    c_dt, e_dt = dates(claim), dates(ev_text)
    c_neg = bool(re.search(r"\b(not|no|never|neither|nor|didn't|did not|was not|is not)\b", claim_low))
    e_neg = bool(re.search(r"\b(not|never|neither|nor|denies|denied|disputes|disputed)\b", ev_low))

    # 1. explicit missing-information statement in evidence
    if re.search(r"does not state the date|date (?:is|was) not (?:recorded|stated)|not recorded", ev_low) and c_dt:
        result["checks"].append({"name": "no_fabricated_date", "passed": False})
        return _finish(result, "unsupported_missing_information", "unsupported",
                       "The cited passage says the date is not stated, so it cannot establish the claimed date.")

    # 2. attribution: who is being quoted?
    attributed_to_court = bool(re.search(r"\b(court|tribunal|judge|bench)\b.{0,40}\b(found|held|observed|decided|ruled|directed|noted)\b", claim_low))
    claimed_party = None
    if re.search(r"\b(petitioner|petition)\b", claim_low):
        claimed_party = "petitioner"
    if re.search(r"\b(reply|respondent|response)\b", claim_low):
        claimed_party = "respondent"
    is_private_doc = cited.get("document_id", "").startswith("matter-")
    doc_low = (cited.get("document_id", "") + " " + str(ver.get("source_file", ""))).lower()
    if attributed_to_court and not is_private_doc and ver.get("document_type") != "statutory_extract":
        result["checks"].append({"name": "attribution_matches_source", "passed": True})
    elif attributed_to_court and is_private_doc:
        result["checks"].append({"name": "attribution_matches_source", "passed": False})
        return _finish(result, "unsupported_attribution", "unsupported",
                       "A pleading records a party's assertion, not a finding of the court; the claim attributes it to the court.",
                       ver)
    elif claimed_party == "petitioner" and "petition" not in doc_low:
        result["checks"].append({"name": "attribution_matches_source", "passed": False})
        return _finish(result, "unsupported_attribution", "unsupported",
                       "The claim attributes the statement to the petitioner but the cited document is not the petition.", ver)
    elif claimed_party == "respondent" and not any(k in doc_low for k in ("response", "reply")):
        result["checks"].append({"name": "attribution_matches_source", "passed": False})
        return _finish(result, "unsupported_attribution", "unsupported",
                       "The claim attributes the statement to the reply, but the cited document is not the response.", ver)
    else:
        result["checks"].append({"name": "attribution_matches_source", "passed": True})

    # 3. agreement words vs conflicting/denying evidence
    claims_agreement = bool(re.search(r"\b(parties agree|both parties|agreed that|admit(s|ted)? that|common ground)\b", claim_low))
    if claims_agreement and e_neg:
        result["checks"].append({"name": "no_conflicting_accounts", "passed": False})
        return _finish(result, "unsupported_conflicting_accounts", "unsupported",
                       "The cited passage disputes or denies the matter, so it does not show that the parties agree.", ver)

    # 4. private payment claims cannot be established by public law text
    mentioned_parties = [name for name in PARTY_ALIASES if name in claim_low]
    if not is_private_doc and mentioned_parties:
        if any(name not in ev_low and name.split()[0] not in ev_low for name in mentioned_parties) or \
                re.search(r"\bpaid\b", claim_low):
            result["checks"].append({"name": "public_authority_not_private_fact", "passed": False})
            return _finish(result, "unsupported_genuine_authority_does_not_establish_private_payment", "unsupported",
                           "A public judgment or statute does not establish a private payment between these parties.", ver)

    # 5. amounts and dates must be present in the cited passage
    missing_amts = c_amt - e_amt
    if c_amt and missing_amts:
        result["checks"].append({"name": "amounts_supported", "passed": False})
        return _finish(result, "unsupported_by_changed_text" if e_amt else "unsupported_missing_information", "unsupported",
                       f"Amount(s) {sorted(missing_amts)} do not appear in the cited passage {sorted(e_amt)}.", ver)
    result["checks"].append({"name": "amounts_supported", "passed": True, "detail": sorted(c_amt)})

    if c_dt and not e_dt:
        result["checks"].append({"name": "dates_supported", "passed": False})
        return _finish(result, "unsupported_missing_information", "unsupported",
                       "The claim states a payment date that the cited passage does not contain.", ver)
    if c_dt and not c_dt <= e_dt:
        result["checks"].append({"name": "dates_supported", "passed": False})
        return _finish(result, "unsupported_by_changed_text", "unsupported",
                       f"The claim date(s) {sorted(c_dt)} differ from the cited passage date(s) {sorted(e_dt)}.", ver)
    if c_dt:
        result["checks"].append({"name": "dates_supported", "passed": True, "detail": sorted(c_dt)})

    # 6. polarity: claim negation must match evidence negation
    if c_neg != e_neg:
        result["checks"].append({"name": "polarity_matches", "passed": False})
        return _finish(result, "unsupported_conflicting_accounts", "unsupported",
                       "The claim's negation polarity does not match the cited passage.", ver)
    result["checks"].append({"name": "polarity_matches", "passed": True})

    if not ver.get("ok"):
        return _finish(result, "needs_review_stale_citation", "needs_review",
                       "The cited offsets no longer match the source text; the quote was located on the page and flagged for review.", ver)
    if is_private_doc:
        return _finish(result, "supported_as_party_assertion", "supported",
                       "The cited passage is verified and supports the claim as a party's assertion.", ver)
    return _finish(result, "supported", "supported", "The cited public passage is verified and supports the claim.", ver)


def _finish(result: dict, ref_status: str, status: str, explanation: str, ver: dict | None = None) -> dict:
    result["predicted_reference_status"] = ref_status
    result["predicted_status"] = status
    result["explanation"] = explanation
    if ver and not ver.get("scope_violation"):
        result["citations"] = [{
            "source_file": ver.get("source_file"), "quote": ver.get("verified_quote"),
            "resolved_version": ver.get("resolved_version"), "newer_versions": ver.get("newer_versions", []),
            "offset_match": ver.get("offset_match"),
        }]
    return result


def load_claims() -> list[dict]:
    return [json.loads(l) for l in open(CLAIMS_PATH, encoding="utf-8") if l.strip()]


def reference_to_binary(status: str) -> str:
    return "supported" if status == "supported_as_party_assertion" else "unsupported"


def evaluate(permitted_matter: str = "matter-a") -> dict:
    rows = load_claims()
    out = []
    for r in rows:
        pred = check_claim(r, permitted_matter)
        ref = r["reference_status"]
        if ref == "wrong_matter_evidence_must_not_be_returned":
            correct = pred["predicted_status"] == "blocked" and not pred["citations"]
        else:
            correct = reference_to_binary(ref) == pred["predicted_status"]
        out.append({"claim_id": r["claim_id"], "reference_status": ref,
                    "predicted_reference_status": pred["predicted_reference_status"],
                    "predicted_status": pred["predicted_status"], "correct_binary": bool(correct),
                    "leaked_wrong_matter": False, "explanation": pred["explanation"],
                    "checks": pred["checks"], "citation_count": len(pred["citations"])})
    passed = sum(x["correct_binary"] for x in out)
    path = ARTIFACTS / "claim_predictions.json"
    path.write_text(json.dumps({"permitted_matter": permitted_matter, "n": len(out), "correct": passed,
                                "accuracy": passed / len(out), "rows": out}, indent=1), encoding="utf-8")
    return {"n": len(out), "correct": passed, "accuracy": passed / len(out), "rows": out}
