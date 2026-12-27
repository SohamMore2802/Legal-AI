from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "student_pack"
DATA = PACK / "data"
ARTIFACTS = ROOT / "artifacts"
CACHE = ARTIFACTS / "cache"
OCR_CACHE = CACHE / "ocr"

for p in (ARTIFACTS, CACHE, OCR_CACHE):
    p.mkdir(parents=True, exist_ok=True)

CORPUS_PATH = DATA / "clean_corpus" / "documents.jsonl"
SPLITS_PATH = DATA / "clean_corpus" / "splits.jsonl"
QUERIES_PATH = DATA / "evaluation" / "retrieval_queries.jsonl"
REFS_PATH = DATA / "evaluation" / "retrieval_reference_passages.jsonl"
CLAIMS_PATH = DATA / "references" / "claim_checks.jsonl"
OCR_REF_PATH = DATA / "references" / "ocr_ground_truth.jsonl"
REVIEW_EXAMPLE_PATH = DATA / "references" / "review_example.json"
MEETINGS_DIR = DATA / "meetings"
MATTERS_DIR = DATA / "matters"
RAW_PDFS_DIR = DATA / "raw_pdfs"
