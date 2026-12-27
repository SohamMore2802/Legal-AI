"""Rebuild indexes and rerun every evaluation, writing artifacts/ and artifacts/REPORT_NUMBERS.md.

Usage:
  python scripts/run_all.py                 # everything except 4-minute meeting fine-tune
  python scripts/run_all.py --train-meetings  # also retrain the role classifier
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vaidh.config import ARTIFACTS, CACHE, CORPUS_PATH
from vaidh.corpus import build_chunks


def run(cmd: list[str]):
    print("\n$", " ".join(cmd), flush=True)
    t = time.time()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"  done in {time.time() - t:.1f}s", flush=True)


def main():
    train_meetings = "--train-meetings" in sys.argv
    # 1. rebuild chunks from the clean corpus (embeddings are cached by content hash)
    for p in [ARTIFACTS / "chunks.jsonl", ARTIFACTS / "citation_graph.json"]:
        p.unlink(missing_ok=True)
    for f in CACHE.glob("extracted/*.json"):
        f.unlink()
    chunks = build_chunks()
    with open(ARTIFACTS / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("chunks rebuilt:", len(chunks), flush=True)
    run([sys.executable, "scripts/eval_extraction.py"])
    run([sys.executable, "scripts/eval_search.py"])
    run([sys.executable, "scripts/make_pairs.py"])
    run([sys.executable, "scripts/train_reranker.py"])
    if train_meetings:
        run([sys.executable, "-c", "from vaidh.meetings import train_and_evaluate; print(train_and_evaluate(epochs=3)['eval_macro_f1'])"])
    run([sys.executable, "scripts/make_minutes.py"])
    run([sys.executable, "scripts/eval_scenarios.py"])
    run([sys.executable, "scripts/eval_optimization.py"])
    run([sys.executable, "-c", "from vaidh.claims import evaluate; print(evaluate('matter-a')['accuracy'])"])
    # consolidated numbers
    out = {}
    for name in ["extraction_eval.json", "search_eval.json", "reranker_eval.json", "meeting_eval.json", "claim_predictions.json",
                 "scenario_checks_eval.json", "optimization_eval.json"]:
        p = ARTIFACTS / name
        out[name] = "present" if p.exists() else "missing"
    (ARTIFACTS / "run_all_status.json").write_text(json.dumps({"artifacts": out}, indent=1))
    print("\nAll evaluations finished.")


if __name__ == "__main__":
    main()
