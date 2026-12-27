# Vaidh

**A local-first legal-document AI workspace** built for the Applied AI assignment at IIT Kanpur.
Vaidh brings document processing, legal search, reranking, client-matter review, meeting minutes,
and reliability checks together in one Streamlit app.

> **Data note:** The supplied assignment pack, client documents, model weights, and generated
> evaluation artifacts are intentionally excluded from this repository. Use only an authorized
> copy of the pack, stored locally in `student_pack/`. Results below are from the local artifacts
> used during development and may vary with data or model versions.

## Contents

- [What the app does](#what-the-app-does)
- [System architecture](#system-architecture)
- [Tech stack](#tech-stack)
- [Quick start](#quick-start)
- [Public deployment](#public-deployment)
- [App pages](#app-pages)
- [Evaluation snapshot](#evaluation-snapshot)
- [Reliability, privacy, and limitations](#reliability-privacy-and-limitations)
- [Run evaluations](#run-evaluations)
- [Repository layout](#repository-layout)

## What the app does

- Extracts text from selected PDF pages, using OCR when the text layer is missing or unreliable.
- Compares sparse, dense, and hybrid legal retrieval, with citations to source documents.
- Reranks retrieved passages and reports ranking metrics.
- Checks claims within a permitted client matter, compares document versions, and creates
  transcript-linked meeting minutes.
- Demonstrates duplicate handling, model-down fallback, client scoping, and measured performance.

## System architecture

```mermaid
flowchart TD
    A["Authorized assignment pack<br/>student_pack/data"] --> B["Extract and normalize<br/>PyMuPDF / EasyOCR"]
    B --> C["Chunked corpus and local caches<br/>artifacts/"]
    C --> D["SearchEngine<br/>BM25 + dense + hybrid"]
    D --> E["Optional graph expansion and reranking"]
    E --> F["Answer with citations or abstention"]
    A --> G["Matter scope and version checks"]
    G --> H["Claim checks and matter comparison"]
    A --> I["Meeting role classifier"]
    I --> J["Transcript-linked minutes"]
    F --> K["Streamlit app"]
    H --> K
    J --> K
    L["Evaluation scripts"] --> C
    L --> M["Metrics and run artifacts<br/>artifacts/*.json"]
    M --> K
```

The Streamlit UI and evaluation scripts use the same `vaidh/` functions. Evaluation metrics are
loaded from local JSON artifacts; interactive searches and matter workflows run through the shared
processing code.

| Layer | Responsibility | Main modules |
|---|---|---|
| UI | Home and five task pages, controls, evidence and metrics | `app.py` |
| Document pipeline | PDF text extraction, OCR fallback, normalization, entities, duplicate detection | `vaidh/extract.py` |
| Corpus and retrieval | Chunking, BM25, dense embeddings, hybrid ranking, cited answers | `vaidh/corpus.py`, `vaidh/search.py`, `vaidh/answer.py` |
| Ranking and graph | Feature-based reranking and optional citation-neighbor boost | `vaidh/rerank.py`, `vaidh/graph.py` |
| Client work | Matter-scoped search, version resolution, comparisons, claim checks | `vaidh/matters.py`, `vaidh/claims.py` |
| Meetings | Role classification and transcript-linked minutes | `vaidh/meetings.py` |
| Evaluation | Extraction, retrieval, training, scenario, and optimization runs | `scripts/` |

## Tech stack

| Area | Technologies |
|---|---|
| App | Python, Streamlit, pandas |
| PDF and OCR | PyMuPDF, EasyOCR, Pillow |
| Search and data | rank-bm25, NumPy, rapidfuzz |
| Models and training | PyTorch, Hugging Face Transformers, Sentence Transformers, scikit-learn |
| Local inputs and outputs | JSON/JSONL, local model and evaluation artifacts |

Models are loaded locally after setup; the app does not call an external AI API at query time.
The first use may download model or OCR weights.

## Quick start

Use Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place an authorized assignment pack under `student_pack/` with the expected `data/` folders:
`clean_corpus/`, `evaluation/`, `references/`, `meetings/`, `matters/`, and `raw_pdfs/`.
The app and evaluation scripts read those files and create caches, downloaded models, and
measurements locally under `artifacts/`.

Start the app:

```powershell
streamlit run app.py
```

If the pack is absent, the app shows Home and explains why task pages are unavailable. Do not commit
the pack, client documents, model weights, or generated artifacts.

## Public deployment

The app is a Streamlit script, not a Vercel serverless function. To publish the code-only demo,
create an app in Streamlit Community Cloud using this repository, branch `main`, and `app.py` as
the entry point. The public deployment intentionally excludes `student_pack/` and `artifacts/`;
Home remains available, while task pages display a notice instead of failing on missing files.
Full workflows require an authorized pack and generated artifacts in a trusted local environment.
Never upload client documents or private model artifacts to the public deployment.

## App pages

| Page | What you can do |
|---|---|
| Home | Navigate the workspace and review its purpose |
| Task 1 · Documents | Inspect selected-page extraction, OCR, entities, and duplicates |
| Task 2 · Legal Search | Compare sparse, dense, and hybrid retrieval; inspect cited answers and filters |
| Task 3 · Reranking | Compare the trained rerankers on the same candidate pool |
| Task 4 · Client Work | Review matters and versions, check claims, and generate meeting minutes |
| Task 5 · Reliability | Review evaluation metrics, supplied scenarios, failures, and optimization results |

Matter selection scopes private-document search. Task 1 processes only the page numbers specified
in the supplied `required_inputs.json`.

## Evaluation snapshot

These are results from the local evaluation artifacts, not guarantees for other corpora or model
versions.

| Area | Check | Result |
|---|---|---|
| Extraction | Controlled English / Hindi OCR pages | CER 0.63% / 0.00% after whitespace normalization |
| Extraction | Entity sample | Precision, recall, and F1 = 1.00 on 10 entities across 3 pages |
| Extraction | Duplicate handling | One byte-identical Hindi statute copy detected and reused |
| Retrieval | Indexed corpus | 12,161 chunks |
| Retrieval | Q01–Q10, Recall@5 / MRR@5 | Sparse 0.600 / 0.550; dense 0.400 / 0.400; hybrid 0.700 / 0.473 |
| Citation graph | Hybrid, graph off → on for Q01/Q07/Q09 | Recall@5 1.000 → 0.667; MRR@5 0.467 → 0.400 |
| Reranking | Validation MRR@5 | Full model A: 0.833; sparse-only model B: 0.778 |
| Reranking | Q01–Q10 Recall@5 / MRR@5 | A: 0.600 / 0.533; B: 0.700 / 0.570 |
| Meetings | Held-out role classification (337 spans) | Macro-F1 0.037 before fine-tuning, 0.759 after; accuracy 0.745 after |
| Claims | Supplied claim cases | 9/9 binary decisions matched expected labels |
| Reliability | Supplied scenario checks | 5/5 passed |
| Optimization | Warm hybrid / scoped search median | 0.111 s / 0.055 s; peak RSS after model/index loading: 4,221.9 MB |

## Reliability, privacy, and limitations

- **Matter boundaries:** `scoped_search` filters to the permitted matter before scoring. Claim checks
  also block cross-matter requests; supplied scenarios cover both Client A and Client B.
- **Version-aware citations:** Old citations resolve to the original version and indicate when a
  newer version exists; superseded versions are excluded from current matter search.
- **Failure behavior:** Corrupt PDFs raise a visible extraction error. If the dense model is
  unavailable, search can return a clearly labelled sparse-only result.
- **Local data:** The assignment pack and generated `artifacts/` are ignored by Git. This is a local
  assignment app, not a production security certification; handle client data accordingly.
- **Retrieval limits:** Q02, Q06, and Q10 were not found in the top five by the evaluated retrieval
  methods. The citation graph reduced scores in its tested set, so its boost is off by default.
- **Reranker split caveat:** An audit found three public-evaluation-sourced passages among
  train-labelled negative rows. The query-family split is enforced, but negative candidates are not
  fully isolated from public evaluation passages; do not treat the reported evaluation as fully
  leakage-free.
- **Model limits:** Entity metrics cover only three pages. Claim checking is rule-based, not a trained
  verifier. The meeting classifier remains weak on FACT and DECISION roles, so generated minutes
  require human review.

For methodology, detailed findings, and further limitations, see [`REPORT.md`](REPORT.md).

## Run evaluations

Install dependencies and place the authorized data pack first. Then run individual checks:

```powershell
python scripts/eval_extraction.py
python scripts/eval_search.py
python scripts/make_pairs.py
python scripts/train_reranker.py
python scripts/make_minutes.py
python scripts/eval_scenarios.py
python scripts/eval_optimization.py
```

To rebuild the chunk cache and rerun the evaluation pipeline:

```powershell
python scripts/run_all.py
```

To also fine-tune the meeting role classifier (CPU training takes several minutes):

```powershell
python scripts/run_all.py --train-meetings
```

Run outputs are written to `artifacts/`; these generated files are intentionally untracked.

## Repository layout

```text
app.py                 Streamlit application
vaidh/                 Extraction, corpus, retrieval, claims, matters, and meeting logic
scripts/               Evaluation, training, and artifact-generation commands
requirements.txt       Python dependencies
REPORT.md              Experiment methodology, results, and detailed discussion
student_pack/          Local-only supplied inputs; not tracked
artifacts/             Local-only models, caches, and generated evaluation results
```
