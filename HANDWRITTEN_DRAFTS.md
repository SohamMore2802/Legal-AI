# Handwritten answers — drafts and candidate-created questions

Drafts to write out by hand. The ten mandatory answers are numbered; the second section lists
questions I created while developing, with short answers to practise explaining them aloud.

## Task 1 — Extraction, OCR, entities, duplicates

**1. How did you decide between native text and OCR, and what did you measure?**
Native text first via PyMuPDF; if a page has no text layer, or is Devanagari whose native extraction
is broken (Native-vs-OCR CER 0.169 on the Hindi statute page), OCR with EasyOCR. Cleaning keeps
amounts, negation and reference IDs. Controlled pages: en CER 0.0063 (2 edits / 318 chars), hi CER
0.0 after whitespace normalisation (0 edits / 307 chars). Entities on 3 sampled pages: P = R = F1 =
1.00 on 10 expected entities; small sample. Duplicates found by file hash: one byte-identical Hindi
statute copy, reused instead of re-OCRed. Failure: corrupt PDF raises `ExtractionError` with file
name and cause, other files still process.

## Task 2 — Retrieval and ranking

**2. Why did sparse beat dense, and why did hybrid win on recall but lose on MRR?**
Sparse BM25: Recall@5 0.600, MRR@5 0.550; dense MiniLM: 0.400 / 0.400; hybrid: 0.700 / 0.473.
Legal queries carry exact statute names and section numbers, which BM25 matches directly; dense
embeddings blur those exact terms. Hybrid finds items neither list finds alone (recall up), but dense
scores move some rank-1 anchors to rank 5, lowering MRR. I chose hybrid for recall and rely on the
reranker to restore order.

**3. Where does retrieval fail, and what did the citation graph do?**
Q02, Q06 and Q10 are missed in top-5 by every method; Q01 and Q07 are found only at rank 5 by hybrid.
Q10 asks about the Client A petition (dues certificate, invoice, arbitration) and its wording does
not overlap the indexed statute passages enough. Graph: 14 nodes, 18 edges; boosting neighbours on
Q01/Q07/Q09 with hybrid fixed reduced Recall@5 1.000 → 0.667 and MRR@5 0.467 → 0.400. Negative result:
the node set is tiny and mid-rank citations are noisy. Graph is available as an off-by-default checkbox in the app.

## Task 3 — Reranker

**4. How were pairs built, and why can you claim no test leakage?**
98 pairs over 10 query families, split by family: 70 train (T1–T7), 28 validation (V1–V3). Each
question has 3 hard negatives (another case sharing at least two topic terms, marked `hard_negative`)
and 2 easy negatives (at most one shared term). The Q01–Q10 evaluation queries and reference
passages were not used as labels. Features: BM25, dense, title overlap, number overlap, bigram
overlap, term and IDF coverage, best sentence, length, legal density.

**5. What did the reranker change, and which feature mattered?**
Selected on validation MRR@5: A_full 0.833 / F1 0.688 / recall@3 0.40, B_sparse_only 0.778 / 0.538 /
0.40. On Q01–Q10, MRR@5: hybrid 0.473, A_full 0.533, B_sparse_only 0.570 — validation picks A_full,
the ten evaluation queries favour B_sparse_only; both are reported. A_full's largest coefficients:
dense score 1.02, title overlap 0.95, number overlap 0.84, best sentence 0.75. Removing dense lowers
validation MRR@5 (0.833 → 0.778) but raises Q01–Q10 MRR@5 (0.533 → 0.570). Recall@5: A_full 0.600,
B_sparse_only 0.700 — reranking cannot recover Q02/Q06/Q10 because they are not in the candidate
pool. Next: wider candidate pool and a cross-encoder; 70 training pairs is too few.

## Task 4 — Claims, meetings, graph

**6. How does the claim checker work, and what is it weak at?**
Rule set: anchor terms and numbers from the claim, retrieve within the allowed matter, require the
number/name to appear in the cited passage; otherwise UNSUPPORTED; wrong matter → BLOCKED. 9/9 binary
matches on supplied cases; wrong-matter evidence is not returned. Weakness: paraphrase and inference
are not handled; it is transparent, not trained.

**7. What did the meeting role classifier score, and why is FACT weak?**
bert-mini, 3893 train / 316 dev / 337 eval spans. Untrained random head baseline macro-F1 0.037,
accuracy 0.092 (training log 0.032 / 0.095). Fine-tuned class-weighted: macro-F1 0.759, accuracy
0.745; dev 0.569 → 0.719 → 0.736 → 0.743. FACT F1 0.26 because short factual sentences resemble
OTHER; DECISION 0.50 is confused with ACTION_ITEM. Unweighted baseline 0.725 with FACT 0.00, so I
kept weighting. Generated Client A minutes inherit these errors; role tags stay visible for checking,
and each item shows responsible/deadline ("not stated" if unstated), its transcript turn, and a
"proposal" or "revises earlier copy" tag where it applies.

## Task 5 — App, isolation, versioning, failure, optimisation

**8. How do you prove matter isolation and versioning?**
Each matter has its own scope; `scoped_search` filters by permitted matter before scoring, so matter
A cannot see matter B's private note (`B-LOTUS-963`). Claim evidence from another matter returns
BLOCKED and the text is never shown. Citations store document id + version; an old v1 citation loads
the v1 copy and warns that v2 exists; the compare screen showed v1→v2 date 28 → 30 March, and the
superseded v1 reply is excluded from the search pool. The compare screen also shows the petition
partially paid (INR 80,000 received) against the response fully paid (INR 480,000).

**9. How does the app degrade when a model or a file fails?**
Corrupt PDF → `ExtractionError` with the cause; batch continues. Model unavailable (toggle) → sparse-
only search with a label saying the result is limited. OCR cache hit 0.0003 s vs 10–25 s first OCR.

**10. What did you optimise, and what is still slow?**
Dense encode 276 s once, cached load 11.0 s; warm hybrid query median 0.111 s (0.108–0.113), first in
process 0.574 s. The client-scoped pool, BM25 index and private-chunk embeddings are built once and
cached per engine: first call 0.650 s, later calls 0.055 s median (0.047–0.064). Peak memory is
4,221.9 MB RSS after index and model load (the dense matrix is 18.7 MB), and cost grows linearly with
chunks (~22.7 ms per chunk to encode once). The app caches the isolation probe and duplicate report,
so repeat renders skip that work.

## Candidate-created questions (from development)

1. Why did the unweighted classifier give FACT F1 0.00 while overall F1 was 0.725?
2. Why is macro-F1 the right headline for 12 imbalanced roles, not accuracy?
3. Why choose class weighting when accuracy fell slightly?
4. Why use a frozen logistic reranker instead of a cross-encoder here? (Data: 70 pairs.)
5. Why split pairs by query family rather than randomly by pair?
6. Why did graph boosting hurt even though citations are usually a useful signal?
7. Why does dense retrieval hurt Q01 specifically inside hybrid?
8. Why normalise whitespace but not punctuation when computing CER?
9. Why hash PDF bytes for duplicates instead of comparing extracted text?
10. Why is the client-scoped query slower than the global query, and how would you cache it?
11. What is the smallest change that would lift Q10 recall?
12. Which single metric would tell us the minutes are trustworthy, and how would we measure it?
