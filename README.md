# Vaidh — applied AI workspace for legal files

Local application and experiments for the Exploration Lab, IIT Kanpur Applied AI assignment.
One app covers all five tasks; every number in the UI is read from a JSON artifact produced by the scripts.

## Quick start

```bash
pip install -r requirements.txt
# OCR fallback uses EasyOCR (downloads its detection/recognition weights on first use).
# Models are downloaded once into artifacts/models/ (all-MiniLM-L6-v2 embeddings,
# bert-mini role classifier). Nothing is sent to an external API at query time.

python scripts/eval_extraction.py     # Task 1: OCR CER, entities, duplicates, failure
python scripts/eval_search.py         # Task 2: sparse/dense/hybrid + graph off/on
python scripts/make_pairs.py          # Task 3: build 98 checked relevance pairs (70 train / 28 val)
python scripts/train_reranker.py      # Task 3: train 2 frozen rerankers + Q01-Q10 eval
python scripts/make_minutes.py        # Task 4: Client A minutes from predicted roles
python -c "from vaidh.claims import evaluate; print(evaluate('matter-a'))"   # Task 4/5 claim checks
python scripts/eval_scenarios.py      # Task 5: supplied scenario checks (5/5)
python scripts/eval_optimization.py   # Task 5: timing and memory measurements
python scripts/run_all.py             # rebuild chunks + rerun all of the above
python scripts/run_all.py --train-meetings   # also fine-tune the role classifier (~4 min, CPU)

streamlit run app.py
```

The supplied assignment pack and generated artifacts are intentionally not tracked. The pack
contains client matter documents, and the generated artifacts include model weights and derived
data. Place an authorized copy of the pack in `student_pack/` before running the evaluation scripts
or app; outputs and downloaded models are created locally under `artifacts/`.

## App layout

The app opens on a Home page with five assignment pages: Task 1 Document Processing, Task 2 Legal
Search, Task 3 Reranking, Task 4 Client Work (matter review and meeting minutes), and Task 5
Reliability & Evaluation. Task 1 reads the exact sample files and page numbers from
`student_pack/data/required_inputs.json` and processes only those pages. Choose a client matter in
the sidebar; private files remain scoped to that matter. Search and model indexes load only when
needed, and the layout stacks controls on narrow screens.

## Where things live

- `vaidh/` — extraction, chunking, search, reranker, claims, matters, graph, answers, meetings.
- `scripts/` — evaluation and training entry points; all write to `artifacts/`.
- `artifacts/` — generated indexes, models, predictions, metrics (created locally; not tracked).
- `student_pack/` — supplied pack, unchanged.
- `REPORT.md` — design decisions, experiments, results, failures and limitations.
- `HANDWRITTEN_DRAFTS.md` — drafts for the ten handwritten answers plus candidate-created questions.

## Key results (from artifacts on this machine)

| Task | Check | Result |
|---|---|---|
| 1 | OCR CER en / hi | 0.63 % / 0.00 % (whitespace-normalised, 318 and 307 reference chars) |
| 1 | Entities (3 checked pages) | P = R = F1 = 1.00 on 10 expected entities |
| 1 | Duplicates | 1 byte-identical Hindi statute copy found and reused |
| 2 | Hybrid retrieval, Q01–Q10 | macro Recall@5 0.70, MRR@5 0.473 (sparse 0.60/0.55; dense 0.40/0.40) |
| 2 | Graph off → on (Q01, Q07, Q09) | Recall@5 1.00 → 0.667; MRR@5 0.467 → 0.400 (negative) |
| 3 | Reranker A selected on 28 held-out pairs (validation MRR@5) | val MRR@5 0.833 vs 0.778 for sparse-only B; Q01–Q10 MRR@5 hybrid 0.473, A 0.533, B 0.570 |
| 3 | Reranker A vs B on Q01–Q10 | A 0.533 vs B 0.570 — validation selects A, the 10 queries favour B; both reported |
| 4 | Role classifier (337 held-out spans) | untrained head macro-F1 0.037 (log 0.032) → fine-tuned 0.759 (weighted), accuracy 0.745 |
| 4 | Claim checks, 9 cases, Client A permitted | 9/9 binary match; wrong-matter evidence blocked, nothing leaked |
| 5 | Failure drill | corrupt PDF raises a clear `ExtractionError`; one-shot model-down toggle returns a labelled sparse-only result |
| 5 | Supplied scenario checks | 5/5 pass (duplicate, revision, scope A, scope B, failure) |
| 5 | Optimisation | warm hybrid median 0.111 s, scoped median 0.055 s; peak RSS 4,221.9 MB (embeddings 18.7 MB) |

## Limitations (details in REPORT.md)

- Q02, Q06 and Q10 fail with every retrieval method on top-5; Q01/Q07 are found only at rank 5 by hybrid.
- Citation graph boosting hurt because the node set is small (14 records) and mid-rank citations are noisy; it is available as an off-by-default checkbox in the app.
- The entity score is on 3 pages, not the full corpus.
- Claim checking is a transparent rule set, not a trained model.
- FACT (0.26) and DECISION (0.50) roles are weak; generated minutes inherit those errors.
