# Vaidh — experiment report

This report covers the five tasks, the approaches tried, the numbers produced on this machine, the
failures, and the limitations. Every number is read from `artifacts/*.json` written by the scripts in
`scripts/` or printed by a direct check of the app's code.

## Approach in one paragraph

Rather than five disconnected notebooks, the work is one small package (`vaidh/`) behind a single
Streamlit app (`app.py`). The app never computes metrics live: it reads cached JSON artifacts and the
same functions the evaluation scripts call, so the UI and the report cannot drift apart.

## Task 1 — Extraction, OCR, entities and duplicates

- **PDF extraction.** `vaidh/extract.py` uses PyMuPDF. For each page it first tries the embedded text
  layer. If the page is image-only, or is Devanagari with a broken `ToUnicode` map, it falls back to
  EasyOCR.
- **Why OCR for Hindi.** The native Hindi statute page extracted mojibake. Measured character error
  rate of native text against OCR was 0.169; the native text contained 6 known legal words against 4
  for OCR on that page, but the native characters were unusable for a Hindi reader. The decision was
  to trust OCR for Devanagari regardless of word counts. An English page that has a good text layer
  keeps its native text (4671 characters, no OCR).
- **Cleaning.** Whitespace and danda spacing are normalised; numbers, `NOT`/`नहीं`, and reference IDs
  are preserved, because they decide amounts and negation in legal text.
- **Results.** On the two controlled pages: English CER 2 edits / 318 chars = 0.0063; Hindi CER 0
  edits / 307 chars = 0.0 after whitespace normalisation (0.0065 exact). Amounts (80,000 and 480,000),
  reference `OCR-2026-004`, and negation were preserved on both pages. Entity extraction on a
  3-page sample gave precision = recall = F1 = 1.00 on 10 expected entities — this is a small sample
  and does not establish corpus-wide entity quality.
- **Duplicates.** Input PDFs were hashed by bytes. One duplicate was found:
  `statute_contract_source_hi_duplicate.pdf` is byte-identical to `statute_contract_source_hi.pdf`.
  The duplicate's text is reused, not re-OCRed, which also cuts OCR time.
- **Failure handling.** A corrupt PDF raises `ExtractionError` with the file name and the underlying
  `FileDataError`; the app shows the error and keeps the rest of the batch running. A missing model
  in the app falls back to sparse-only retrieval and labels the result as limited.

## Task 2 — Retrieval over the legal corpus

- **Corpus.** 12,161 chunks across `student_pack/clean_corpus` (statutes, extracts, judgments). Chunks
  carry `document_id`, title, court, date and offsets so a hit maps back to the source.
- **Three retrievers.** Sparse is BM25 (`rank_bm25`). Dense is `all-MiniLM-L6-v2` mean-pooled
  embeddings stored in a NumPy matrix, cosine similarity. Hybrid combines both score lists; the
  ranking is compared on the same Q01–Q10 evaluation queries.
- **Results, top-5, macro over 10 queries:** sparse Recall@5 0.600 / MRR@5 0.550; dense 0.400 / 0.400;
  hybrid 0.700 / 0.473. Sparse is strongest on this small, term-heavy legal query set; dense alone
  misses exact statute names and section numbers. Hybrid lifts recall by finding items sparse misses,
  but its MRR is lower than sparse because dense scores pull some anchors down from rank 1 to rank 5.
- **Per query (hybrid):** Q01 and Q07 found at rank 5, Q03 rank 3, Q04/Q05/Q08/Q09 rank 1,
  Q02/Q06/Q10 not found in top 5. Failures are reported in the app under "What failed".
- **Confidence and abstention.** `answer_from_results` reports confidence on one 0–1 scale: reranker
  probability when present, otherwise the hybrid score relative to rank 1 in both lists. Below
  `min_score` 0.35 it abstains with a "supplied text is not enough" message instead of guessing.
  With hybrid retrieval all ten queries answer (0.97–1.00). With reranker A all ten answer, Q10
  weakest at 0.443; reranker B abstains on Q10 (0.223) because that match is weak.
- **Citation graph (negative result).** A 14-node, 18-edge citation graph between documents was built
  and used to boost neighbours of top hits. On Q01, Q07, Q09 with hybrid fixed, graph off → on moved
  Recall@5 1.000 → 0.667 and MRR@5 0.467 → 0.400. The mid-rank boost displaced the direct anchor on
  Q01, and with only 14 nodes most neighbours are not relevant. The graph is available in the app
  through a "Use citation graph boost (graph on)" checkbox, off by default; this is a genuine
  negative result, not a tuned win.
- **Filter demo in the app.** The Research screen has a "Filter demo" expander that runs the same
  query unfiltered and filtered (court, date and document-type filters) and shows which results a
  filter keeps or drops, plus how many corpus chunks lack court, date or type metadata. It shows two
  limits directly: filters match metadata only, so a misleading word match inside a permitted
  document is not caught, and a date cut-off excludes later decisions (for example the revised v2
  reply) by design.

## Task 3 — Reranker

- **Training pairs.** 98 pairs over 10 query families, split by family so no query's passages appear
  in both train and validation: 70 train (T1–T7) and 28 validation (V1–V3). Each question has three
  hard negatives (another case sharing at least two topic terms — a misleading word match that BM25
  likes) and two easy negatives (at most one shared term), marked `hard_negative` in the pairs file;
  28 hard negatives were found in all. The evaluation queries Q01–Q10 and the reference passages
  were not used as labels.
- **Features.** BM25 score, dense score, title overlap, number/section overlap, bigram overlap, query
  term coverage, IDF-weighted coverage, best-sentence match, passage length, legal-term density.
- **Two frozen models.** A_full uses all features; B_sparse_only uses BM25 and lexical features only.
  Both are logistic regression trained on the 70 pairs and selected on validation **MRR@5**, the
  ranking metric the handbook asks for.
- **Results.** Validation: A_full MRR@5 0.833, F1 0.688, recall@3 0.40, accuracy 0.643;
  B_sparse_only MRR@5 0.778, F1 0.538, recall@3 0.40, accuracy 0.571. A_full is selected.
  On Q01–Q10: hybrid MRR@5 0.473; A_full 0.533 (Recall@5 0.600); B_sparse_only 0.570
  (Recall@5 0.700). On the six questions hybrid answers, macro MRR@5 is 0.556 (A_full),
  0.617 (B_sparse_only), 0.422 (hybrid). Reported plainly: validation picks A_full, but B_sparse_only
  scores higher on the ten evaluation questions; the selection used validation pairs only, and 28
  validation pairs and 10 questions are both small samples.
- **Coefficients.** A_full's largest are dense similarity 1.02, title overlap 0.95, number overlap
  0.84 and best-sentence match 0.75. Removing the dense feature (B_sparse_only) lowers validation
  MRR@5 (0.833 → 0.778) but raises Q01–Q10 MRR@5 (0.533 → 0.570), so the dense feature helps on the
  validation pairs and not on the ten evaluation queries. A_full's Recall@5 0.600 means it cannot
  recover Q02/Q06/Q10, which were never in the top-5 candidate pool.
- **What I would do next.** Add retrieval candidates from a wider top-k (the candidate pool exists
  in the eval) and evaluate a small cross-encoder; 70 training pairs is too few for a learned scorer.

## Task 4 — Claim checking, meeting roles/minutes, graph

- **Claim checker.** `vaidh/claims.py` splits a claim into anchor terms, retrieves evidence within the
  permitted matter scope, and requires the cited evidence to contain the claim's numbers/names.
  Outcomes are SUPPORTED / UNSUPPORTED / BLOCKED. On the 9 supplied claim cases, 9/9 binary decisions
  matched the expected label (C01/C03/C06 supported; C02/C04/C05/C08/C09 unsupported; C07 blocked
  because it asks for another matter). Wrong-matter evidence is never returned in the response.
  This is a transparent rule set, not a trained model; it will miss paraphrases.
- **Meeting classifier.** 12 span roles (FACT, DECISION, ACTION_ITEM, …). `bert-mini` fine-tuned on
  3893 train / 316 dev spans, evaluated on 337 held-out spans. An untrained randomly initialised
  head scored macro-F1 0.037 / accuracy 0.092 on the eval split, with per-class scores in
  `meeting_eval.json` → `initial_frozen`; the training log's own untrained check recorded 0.032 /
  0.095. After fine-tuning (class-weighted loss, 4 epochs, dev-selected), macro-F1 0.759 /
  accuracy 0.745. Dev F1 rose 0.569 → 0.719 → 0.736 → 0.743 across epochs. Per label: OPEN_QUESTION
  0.96, SCHEDULED_EVENT 0.94, LEGAL_REFERENCE 0.93, DEADLINE 0.92, ACTION_ITEM 0.89,
  LEGAL_INTERPRETATION 0.89, RISK 0.87, RECOMMENDATION 0.85; weak: FACT 0.26, DOCUMENT_STATUS 0.46,
  DECISION 0.50, OTHER 0.63. An unweighted baseline scored 0.725 with FACT F1 0.00; class weighting
  was chosen because FACT is the role minutes rely on. FACT remains weak mainly because short
  factual sentences look like OTHER.
- **Minutes.** `scripts/make_minutes.py` builds Client A minutes from the classifier's predicted
  roles (45 spans). Each action item shows a Responsible person and a Deadline, written as
  "not stated" when the span and its turn do not say; these are filled only from the text ("I will…"
  names the speaker, a named speaker or a date in the span gives the other). Every item names its
  transcript turn (turn ID, speaker, classifier confidence) so it can be checked against the
  transcript. RECOMMENDATION spans containing proposal language are tagged "Proposal for discussion
  — not an agreed action or task", and DECISION or ACTION_ITEM spans that correct, cancel or
  supersede an earlier copy or decision are tagged "Revises an earlier copy or decision" (for
  example the corrected-reply item sourced to M04). The generated minutes inherit the classifier's
  errors: a missed FACT or a DECISION labelled ACTION_ITEM changes the summary. The app displays
  the role tags next to every line so a human can check them.
- **Hindi/mixed-language note.** The supplied meeting audio is English; for a mixed-language meeting
  the classifier would need a multilingual backbone, and transcription quality (not classification)
  would dominate. No Whisper run was part of this submission.

## Task 5 — App, isolation, versioning, failure and optimisation

- **App.** Five screens: Research (search + draft answer with citations), Case review (claim check
  against permitted matter), Meetings (classify + minutes), Matter compare (v1 vs v2 diff), Report
  (metrics and failures). Model-down toggle shows sparse-only fallback with a label. A "Reset demo"
  button clears session state and caches.
- **Isolation.** Matter A and matter B documents live in separate scopes. `scoped_search` filters by
  permitted matter before scoring; cross-matter evidence is blocked in the claim checker and never
  echoed. Tests cover search and claim paths; the matter compare screen diffed v1 vs v2 and showed the
  date change 28 → 30 March and the moved paragraph. The private note in matter B (`B-LOTUS-963`) is
  not visible from matter A.
- **Versioning.** Citations store document id + version. Opening an old v1 citation resolves the old
  document copy and flags that a newer v2 exists; it does not silently show v2 text. The superseded
  v1 reply is excluded from the matter's search pool, so search returns the current v2 only.
- **Payment comparison.** `compare_matters` aligns payment status, amount paid, amount remaining,
  amount total and payment date across a matter's documents. For Client A the petition is partially
  paid (INR 80,000 received) while the response records full payment (INR 480,000, 30 March against
  the petition's 28 March); the invoice total agrees at INR 480,000.
- **Scenario checks.** `scripts/eval_scenarios.py` runs the five supplied scenario checks in
  `student_pack/data/scenario_checks.json` against the code and writes
  `artifacts/scenario_checks_eval.json`: 5/5 pass (duplicate reuse, v1→v2 revision, matter A scope,
  matter B scope, corrupt-PDF failure).
- **Duplicates on upload.** PDFs uploaded in the app are hashed and compared with the manifest; a
  byte-identical upload is reported as reused, not indexed as a new record.
- **Failure drill.** Corrupt PDF → `ExtractionError`; model unavailable → labelled sparse-only result.
  OCR is retried once; duplicate pages use cached text.
- **Optimisation (`artifacts/optimization_eval.json`).** 12,161 chunks. One-time dense encode took
  276 s; a cached index load takes 11.0 s; OCR cache hit 0.0003 s vs 10–25 s first OCR per page.
  Hybrid query first-in-process 0.574 s, warm median 0.111 s (0.108–0.113 s). A client-scoped query
  used to rebuild BM25 over 12k chunks and encode private chunks one at a time (0.650 s first call);
  the client pool, BM25 index and private-chunk embeddings are now built once and cached per engine,
  so later scoped queries take 0.055 s median (0.047–0.064 s). In the app the client-isolation probe
  and duplicate report are cached too, so repeat renders skip that work.
- **Memory and growth.** Peak process memory (RSS) was 4,221.9 MB after the index and models loaded,
  up from 167.2 MB at start; the dense embedding matrix itself is 18.7 MB (12,161 × 384 float32), so
  most memory is the loaded embedding, reranker and OCR models, not the corpus. Growth is linear in
  corpus size: about 22.7 ms per chunk to encode once (276 s / 12,161 chunks), BM25 index build
  scales with total tokens, and the embedding matrix grows by 1.5 KB per chunk. At 10× the corpus
  the one-time encode would be roughly 46 minutes and the embeddings about 187 MB. The content-hash
  caches mean this cost is paid once per changed corpus, not per run or per query.

## AI-tool disclosure and what I can defend

AI coding tools were used to help draft code and this report. I re-ran every script and read the
artifacts; I can explain the chunker, the score fusion, the pair labelling, the training loop and the
isolation checks. What I cannot yet claim: corpus-wide entity accuracy (3 pages only), a tuned graph
boost (negative result), or a multilingual classifier.

## Reproduction

```bash
pip install -r requirements.txt
python scripts/eval_extraction.py
python scripts/run_all.py
streamlit run app.py
```

`scripts/run_all.py` rebuilds the chunk cache and reruns the evaluation scripts (extraction, search,
pairs, reranker, minutes, scenario checks, optimisation); `--train-meetings` also fine-tunes the
classifier (~4 min on CPU).
