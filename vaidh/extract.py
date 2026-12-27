"""PDF text extraction: native text first, OCR fallback, duplicate detection, entities.

Nothing here reads the reference files; extraction works from the PDFs themselves.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import fitz  # PyMuPDF

from .config import CACHE, OCR_CACHE

_ocr_readers: dict[str, object] = {}

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_ocr(text: str, language: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.translate(DEVANAGARI_DIGITS)
    text = text.replace("|", "।").replace("।।", "।")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\s+([,.;:।])", r"\1", text)
    text = re.sub(r"\b(OCR|INV|PO|TXN)\s+(20\d{2})\s*[-–]?\s*(\d{3,})\b", r"\1-\2-\3", text)
    if language == "hi":
        # OCR reads the colon after a label as visarga (ः); restore the colon when
        # it follows a label-like word and precedes a value.
        text = re.sub(r"(संख्या|राशि|राशिः|संख्याः)\s*[:ः]", lambda m: m.group(1).rstrip("ः") + ":", text)
        text = re.sub(r"([\u0900-\u097F])ः\s*(?=\S)", r"\1:", text)
        text = re.sub(r"([\u093E-\u094D])\u093C", r"\1", text)
        text = re.sub(r"(?<=[\u0900-\u097F])[lI](?=\s|$)", "।", text)
    return text.strip()


def _reader(key: str):
    if key not in _ocr_readers:
        import easyocr

        langs = ["en"] if key == "en" else ["hi", "en"]
        _ocr_readers[key] = easyocr.Reader(langs, gpu=False, verbose=False)
    return _ocr_readers[key]


def ocr_page(pdf_path: str | Path, page_index: int, language: str = "en", dpi: int | None = None) -> str:
    """OCR one page (zero-based index). Results are cached by file hash + page."""
    digest = sha256_file(pdf_path)
    cache_file = OCR_CACHE / f"{digest[:16]}_p{page_index + 1}_{language}.txt"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")
    import numpy as np

    doc = fitz.open(str(pdf_path))
    page = doc[page_index]
    if dpi is None:
        dpi = 250 if language == "en" else 110
    pix = page.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]
    reader = _reader("en" if language == "en" else "hi")
    lines = reader.readtext(img, detail=1, paragraph=True, mag_ratio=1.5)
    text = "\n".join(t for _, t in lines)
    text = normalize_ocr(text, language)
    cache_file.write_text(text, encoding="utf-8")
    return text


def looks_garbled(text: str) -> bool:
    """Devanagari PDFs with a broken font map contain long runs without matras or
    common words; flag pages whose native text fails basic sanity checks."""
    if not text.strip():
        return True
    deva = re.findall(r"[\u0900-\u097F]+", text)
    if not deva:
        return False
    # broken maps turn 'अधिनियम' into 'अविवियम' etc.: count known legal words
    known = ("अधिनियम", "संविदा", "करार", "धारा", "अनुच्छेद", "प्रस्ताव", "स्वीकृति")
    hits = sum(text.count(w) for w in known)
    return hits == 0 and len(text) > 200


class ExtractionError(RuntimeError):
    pass


def extract_pdf(path: str | Path, ocr_language: str = "en", force_ocr: bool = False) -> dict:
    return _extract_pdf(path, ocr_language, force_ocr)


def extract_pdf_pages(path: str | Path, page_numbers: list[int], ocr_language: str = "en",
                      force_ocr: bool = False) -> dict:
    """Extract selected 1-based PDF pages without processing the rest of the file."""
    return _extract_pdf(path, ocr_language, force_ocr, page_numbers)


def _extract_pdf(path: str | Path, ocr_language: str, force_ocr: bool,
                 page_numbers: list[int] | None = None) -> dict:
    path = Path(path)
    try:
        doc = fitz.open(str(path))
    except ExtractionError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ExtractionError(f"Could not read PDF '{path.name}': {type(e).__name__}: {e}") from e
    try:
        page_count = doc.page_count
        if page_count == 0:
            raise ExtractionError(f"{path.name}: PDF has no pages")
        if page_numbers is None:
            selected_pages = list(range(1, page_count + 1))
        else:
            if not page_numbers or any(type(number) is not int for number in page_numbers):
                raise ValueError("page_numbers must contain one or more integer page numbers")
            if len(set(page_numbers)) != len(page_numbers):
                raise ValueError("page_numbers must not contain duplicates")
            invalid = [number for number in page_numbers if number < 1 or number > page_count]
            if invalid:
                raise ValueError(f"Page number(s) {invalid} are outside this PDF's 1-{page_count} range")
            selected_pages = page_numbers

        pages = []
        for page_number in selected_pages:
            page = doc.load_page(page_number - 1)
            native = page.get_text()
            method = "native"
            text = native
            if force_ocr or len(native.strip()) < 20 or looks_garbled(native):
                text = ocr_page(path, page_number - 1, ocr_language)
                method = "ocr"
            pages.append({"page": page_number, "method": method, "text": text, "native_text": native,
                          "has_images": bool(page.get_images())})
        full = ""
        offsets = []
        for page in pages:
            start = len(full)
            full += page["text"]
            offsets.append({"page": page["page"], "method": page["method"], "start": start, "end": len(full)})
        return {"path": str(path), "pages": pages, "text": full, "page_offsets": offsets,
                "page_count": page_count, "sha256": sha256_file(path)}
    finally:
        doc.close()


def find_duplicates(paths: list[str | Path]) -> list[dict]:
    """Byte-identity duplicate detection; duplicate pages are never re-extracted."""
    seen: dict[str, str] = {}
    content_seen: dict[str, str] = {}
    out = []
    for p in paths:
        try:
            digest = sha256_file(p)
            with fitz.open(str(p)) as d:
                page_texts = [pg.get_text() for pg in d]
                if sum(len(t.strip()) for t in page_texts) > 50:
                    basis = "\x00".join(page_texts)
                else:
                    basis = "\x00".join(pg.get_pixmap(dpi=40).tobytes().hex() for pg in d)
                pages = d.page_count
        except Exception as e:  # noqa: BLE001
            out.append({"path": str(p), "sha256": None, "pages": None, "duplicate_of": None,
                        "matched_by": None, "reused": False, "error": f"{type(e).__name__}: {e}"})
            continue
        content = hashlib.sha256(basis.encode()).hexdigest()
        match = seen.get(digest) or content_seen.get(content)
        out.append({"path": str(p), "sha256": digest, "pages": pages,
                    "duplicate_of": match, "matched_by": "bytes" if seen.get(digest) else ("content" if match else None),
                    "reused": bool(match), "error": None})
        seen.setdefault(digest, str(p))
        content_seen.setdefault(content, str(p))
    return out


# --------------------------------------------------------------------------- entities
AMOUNT_RE = re.compile(r"(?:INR|Rs\.?|₹)\s?([0-9][0-9,]*(?:\.[0-9]+)?)|([0-9][0-9,]{2,})\s*(?:रुपये|रु\.)")
REF_RE = re.compile(r"\b(?:INV|PO|TXN|OCR|A-CEDAR)-[A-Z0-9-]+\b")
SECTION_RE = re.compile(r"\b(?:Section|Sec\.?|s\.)\s*([0-9]+[A-Za-z]?)\b")
DATE_RE = re.compile(
    r"\b([0-9]{1,2})(?:st|nd|rd|th)?\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+([0-9]{4})\b"
    r"|\b([0-9]{4})-([0-9]{2})-([0-9]{2})\b"
    r"|\b([0-9]{1,2})[./-]([0-9]{1,2})[./-]([0-9]{4})\b"
)
ACT_RE = re.compile(r"\b((?:[A-Z][A-Za-z]+\s+){0,5}(?:Act|Code)(?:,\s*[0-9]{4})?)\b")


def extract_entities(text: str) -> list[dict]:
    ents = []
    for m in AMOUNT_RE.finditer(text):
        raw_amount = m.group(1) or m.group(2)
        ents.append({"type": "amount", "text": m.group(0), "value": int(re.sub(r"[^0-9]", "", raw_amount) or 0),
                     "start": m.start(), "end": m.end(), "negated": _negated(text, m.start())})
    for m in REF_RE.finditer(text):
        ents.append({"type": "reference", "text": m.group(0), "start": m.start(), "end": m.end()})
    for m in SECTION_RE.finditer(text):
        ents.append({"type": "section", "text": m.group(0), "value": m.group(1), "start": m.start(), "end": m.end()})
    for m in DATE_RE.finditer(text):
        ents.append({"type": "date", "text": m.group(0), "start": m.start(), "end": m.end()})
    for m in ACT_RE.finditer(text):
        name = m.group(1).strip()
        if len(name.split()) >= 2 and name not in {e["text"] for e in ents}:
            ents.append({"type": "act", "text": name, "start": m.start(), "end": m.end()})
    ents.sort(key=lambda e: (e["start"], e["type"]))
    return ents


def _negated(text: str, pos: int) -> bool:
    window = text[max(0, pos - 60):pos].lower()
    return bool(re.search(r"\b(not|no|never|none|neither|nor)\b", window))
