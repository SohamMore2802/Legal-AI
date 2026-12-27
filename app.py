"""Vaidh — local applied-AI workspace for lawyers (Streamlit UI).

Run: streamlit run app.py
All data stays local under student_pack/ and artifacts/.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from vaidh.answer import answer_from_results
from vaidh.claims import check_claim, load_claims
from vaidh.config import ARTIFACTS, PACK, RAW_PDFS_DIR
from vaidh.corpus import load_documents
from vaidh.extract import ExtractionError, extract_entities, extract_pdf, extract_pdf_pages, find_duplicates, looks_garbled
from vaidh.graph import build_graph, graph_expand
from vaidh.matters import (CLIENT_NAMES, MATTERS, compare_matters, matter_documents,
                           matter_fields, petition_query, prefix_alignment, resolve_version, scoped_search,
                           scoped_search_filtered)
from vaidh.meetings import RoleClassifier, generate_minutes, load_split, predict_meeting
from vaidh.rerank import Reranker
from vaidh.search import SearchEngine, load_queries

st.set_page_config(page_title="Vaidh · Applied AI", layout="wide", page_icon="V")

CSS = """
<style>
:root { --ink:#202824; --muted:#68736d; --paper:#f6f7f4; --card:#ffffff; --accent:#416b58; --line:#e1e7e1; }
.stApp { background: var(--paper); color: var(--ink); }
h1, h2, h3 { color: var(--ink); letter-spacing: -0.025em; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1120px; }
section[data-testid="stSidebar"] { background: #f0f3ef; border-right: 1px solid var(--line); }
div[data-testid="stMetricValue"] { color: var(--accent); }
.stButton>button { border-radius: 9px; min-height: 42px; font-weight: 600; }
.stButton>button[kind="primary"] { background: var(--accent); border-color: var(--accent); }
.stButton>button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.cite { color: var(--muted); font-size: 0.82rem; font-family: ui-monospace, monospace; }
.notice { background:#f3f7f3; border-left: 4px solid var(--accent); padding: .7rem .9rem; border-radius: 6px; margin: .4rem 0; }
.ok { background:#edf5ef; border-left: 4px solid #2f6b3a; padding: .6rem .9rem; border-radius: 6px; }
.bad { background:#fbefed; border-left: 4px solid #9b2c2c; padding: .6rem .9rem; border-radius: 6px; }
.hero { background: linear-gradient(120deg, #eaf1eb, #f4f6f1); border: 1px solid var(--line); border-radius: 18px; padding: clamp(1.5rem, 4vw, 3rem); margin: .3rem 0 1.3rem; }
.hero-kicker { color: var(--accent); font-size: .76rem; font-weight: 700; letter-spacing: .12em; }
.hero h1 { margin: .65rem 0 .4rem; font-size: clamp(2rem, 5vw, 3.25rem); }
.hero p { color: var(--muted); font-size: 1.08rem; margin: 0; max-width: 680px; }
@media (max-width: 768px) {
  .block-container { padding-left: .8rem; padding-right: .8rem; }
  [data-testid="stHorizontalBlock"] { flex-direction: column; gap: .8rem; }
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important;
  }
  [data-testid="stImage"] img { max-width: 100%; height: auto; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading corpus indexes and models…")
def get_engine():
    return SearchEngine()


@st.cache_resource(show_spinner="Loading role classifier…")
def get_classifier():
    return RoleClassifier()


@st.cache_resource
def get_graph():
    p = ARTIFACTS / "citation_graph.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else build_graph()


@st.cache_resource
def get_reranker(name: str):
    return Reranker.load(ARTIFACTS / "models" / f"{name}.pkl")


@st.cache_data
def load_required_inputs():
    return json.loads((PACK / "data" / "required_inputs.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Checking public corpus coverage…")
def corpus_coverage():
    documents = load_documents()
    return len(documents), sum(len(document["text"].split()) for document in documents)


@st.cache_data(show_spinner=False)
def isolation_probe(matter: str):
    return scoped_search(get_engine(), matter, "INR 480,000 payment date settlement invoice", "hybrid", k=15)


@st.cache_data(show_spinner=False)
def duplicate_report(paths: tuple[str, ...]):
    return find_duplicates([Path(p) for p in paths])


def load_json(name, default=None):
    p = ARTIFACTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def render_pdf_highlight(pdf_path: Path, page_no: int, quote: str):
    """Render a PDF page as an image with the quoted passage highlighted."""
    import fitz
    from PIL import Image

    doc = fitz.open(str(pdf_path))
    page = doc[page_no - 1]
    rects = page.search_for(quote) if quote else []
    if not rects and quote:
        rects = page.search_for(quote[:60])
    if rects:
        annot = page.add_highlight_annot(rects[0])
        annot.update()
    pix = page.get_pixmap(dpi=100)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img, bool(rects)


def matter_pdf(source_file: str) -> Path:
    return RAW_PDFS_DIR.parent.parent / source_file


# ------------------------------------------------------------------ navigation
TASK_PAGES = [
    "Task 1 · Documents",
    "Task 2 · Legal Search",
    "Task 3 · Reranking",
    "Task 4 · Client Work",
    "Task 5 · Reliability",
]
SCREENS = ["Home", *TASK_PAGES]
if "navigation_page" not in st.session_state:
    configured_page = os.environ.get("VAIDH_SCREEN")
    st.session_state["navigation_page"] = configured_page if configured_page in SCREENS else "Home"


def navigate_to(page: str):
    st.session_state["navigation_page"] = page


st.sidebar.title("Vaidh")
st.sidebar.caption("Applied AI · five task pages")
screen = st.sidebar.radio("Pages", SCREENS, key="navigation_page", label_visibility="collapsed")
st.sidebar.divider()
matter_id = st.sidebar.selectbox("Client matter", MATTERS, format_func=lambda m: CLIENT_NAMES[m])
st.sidebar.caption("Client files stay local and separate.")
if st.sidebar.button("Reset session"):
    st.session_state.clear()
    st.cache_data.clear()
    st.rerun()

task4_section = None
if screen == "Task 4 · Client Work":
    task4_section = st.radio("Task 4", ["Matter review", "Meeting minutes"], horizontal=True)

pack_available = (PACK / "data" / "required_inputs.json").is_file()
if screen != "Home" and not pack_available:
    st.title(screen)
    st.info(
        "This public deployment does not include the supplied assignment pack or generated "
        "artifacts. Use a local copy with an authorized pack to run the task workflows."
    )
    st.stop()

# ================================================================== HOME
if screen == "Home":
    if not pack_available:
        st.info(
            "Public demo mode: assignment data and generated artifacts are not bundled. "
            "Task workflows require an authorized local pack."
        )
    st.markdown(
        "<div class='hero'><div class='hero-kicker'>VAIDH · APPLIED AI ASSIGNMENT</div>"
        "<h1>Five tasks. One clear workflow.</h1>"
        "<p>Process documents, search legal sources, rerank evidence, review client matters, "
        "and inspect reliability — locally and with source links.</p></div>",
        unsafe_allow_html=True,
    )
    metrics = st.columns(3)
    metrics[0].metric("Assignment tasks", "5")
    metrics[1].metric("Client matters", str(len(MATTERS)))
    metrics[2].metric("Data handling", "Local-first")
    st.subheader("Explore the assignment")
    cards = [
        ("Task 1 · Documents", "Extract assigned PDF pages, inspect OCR/entities, and check duplicates."),
        ("Task 2 · Legal Search", "Compare sparse, dense and hybrid retrieval with cited answers."),
        ("Task 3 · Reranking", "Score the same hybrid candidate pool with both trained rerankers."),
        ("Task 4 · Client Work", "Compare versions, verify claims, and create scoped meeting minutes."),
        ("Task 5 · Reliability", "Review failure handling, client isolation, and measured performance."),
    ]
    for start in range(0, len(cards), 3):
        columns = st.columns(3)
        for column, (page, description) in zip(columns, cards[start:start + 3]):
            with column:
                with st.container(border=True):
                    st.subheader(page)
                    st.caption(description)
                    st.button("Open task", key=f"home_{page}",
                              on_click=navigate_to, args=(page,), type="primary")
    st.caption("Private matter files stay scoped to the selected client. Public legal sources are shared.")

# ================================================================== RESEARCH
elif screen == "Task 2 · Legal Search":
    engine = get_engine()
    simulate_model_down = st.session_state.get("simulate_model_down_value", False)
    st.title("Task 2 · Legal Search")
    st.caption("Compare sparse, dense and hybrid retrieval. Answers are extractive and linked to source passages.")
    try:
        required_corpus = load_required_inputs()["corpus"]
        record_count, word_count = corpus_coverage()
    except (OSError, json.JSONDecodeError, KeyError) as e:
        st.error(f"Could not verify corpus coverage ({type(e).__name__}): {e}")
        st.stop()
    coverage = st.columns(3)
    coverage[0].metric("Public records", f"{record_count} / {required_corpus['required_records']}")
    coverage[1].metric("Corpus words", f"{word_count:,} / {required_corpus['required_words']:,}")
    coverage[2].metric("Indexed passages", f"{len(engine.chunks):,}")
    if record_count < required_corpus["required_records"] or word_count < required_corpus["required_words"]:
        st.warning("The public corpus is below the assignment's required coverage.")
    qs = load_queries()
    qopts = {f"{q['query_id']} · {q['question'][:70]}": q for q in qs}
    if not qopts:
        st.error("No example questions are available. Check the assignment retrieval data.")
        st.stop()
    picked = st.selectbox("Example questions from the evaluation set", list(qopts))
    default_q = qopts[picked]["question"]
    question = st.text_area("Question", value=default_q, height=80)
    c1, c2, c3 = st.columns(3)
    method = c1.radio("Retrieval", ["hybrid", "sparse", "dense"], horizontal=False)
    style = c2.selectbox("Answer style", ["Concise", "Explained", "Source-only"])
    scope = c3.selectbox("Scope", ["Public corpus", f"Public + {CLIENT_NAMES[matter_id]} private documents"])
    qobj = qopts[picked]
    f = {"court": qobj.get("court"), "decision_date_to": qobj.get("decision_date_to"), "document_type": qobj.get("document_type")}
    c5, c6 = st.columns([1, 1])
    use_filters = c5.checkbox("Apply selected question's court/date/type filters", value=True)
    use_graph = c6.checkbox("Graph boost (Hybrid only)", value=False, disabled=method != "hybrid",
                            help="Re-rank the same filtered Hybrid top-20 pool; no new passages are added.")
    filters = f if use_filters else {}
    query = question
    if qobj.get("input_type") == "petition" and question.strip() == qobj["question"].strip():
        query = petition_query(question)
        st.markdown('<div class="notice">Q10 uses the petition question plus keywords derived from the uploaded Client A petition as query context (same query across methods).</div>', unsafe_allow_html=True)
    if st.button("Search and draft", type="primary", disabled=not question.strip()):
        err = None
        results = []
        step = "dense retrieval" if method in ("dense", "hybrid") else "sparse retrieval"
        simulated_failure = False
        try:
            if simulate_model_down and method in ("dense", "hybrid"):
                step = "dense retrieval"
                simulated_failure = True
                raise RuntimeError("preferred embedding model unavailable (simulated)")
            step = "retrieval"
            candidate_k = 20 if use_graph else 10
            if scope.startswith("Public +"):
                results = scoped_search_filtered(engine, matter_id, query, method=method, k=candidate_k, filters=filters)
            else:
                results = engine.search(query, method, filters, k=candidate_k)
            if use_graph:
                step = "citation graph"
                seeds = [dict(r) for r in results]
                for r in seeds:
                    r["score"] = 1.0 / (60 + r["rank"])
                results = graph_expand(engine, query, seeds, get_graph(), k=8)
        except Exception as e:  # noqa: BLE001
            err = {"error": "model_unavailable" if simulated_failure else type(e).__name__,
                   "step": step, "detail": str(e)}
            try:
                if scope.startswith("Public +"):
                    results = scoped_search_filtered(engine, matter_id, query, method="sparse", k=5, filters=filters)
                else:
                    results = engine.search(query, "sparse", filters, k=5)
            except Exception as fallback_error:  # noqa: BLE001
                st.error(f"Sparse fallback also failed ({type(fallback_error).__name__}): {fallback_error}")
                results = []
            else:
                for r in results:
                    r["limited"] = True
        if simulated_failure:
            st.session_state["simulate_model_down_value"] = False
            st.session_state["simulate_model_down_toggle"] = False
        if err:
            st.error(f"Search failed during {err['step']} ({err['error']}): {err['detail']}")
            if results:
                st.warning("Showing a limited sparse-only result. Dense or other requested evidence may be missing.")
        if results:
            max_s = {"Concise": 3, "Explained": 5, "Source-only": 5}[style]
            ans = answer_from_results(question, results, max_sentences=max_s)
            if style == "Source-only":
                ans["answer"] = " ".join(f"“{c['quote']}” [{c['document_id']} @ {c['offset_start']}-{c['offset_end']}]" for c in ans["citations"]) or ans["answer"]
            st.subheader("Draft answer")
            if use_graph:
                st.caption("Graph boost is on (graph on): linked records from the same top-20 pool get a bonus; the expander shows any graph edge used.")
            st.write(ans["answer"])
            st.caption(f"Status: {ans['status']} · extractive (sentences quoted, not generated) · {len(ans['citations'])} citation(s)")
            if err:
                st.caption("LIMITED RESULT: sparse retrieval only; dense evidence may be missing.")
            for r in results:
                with st.expander(f"{r['rank']}. {r.get('title','')[:95]}  —  {r.get('document_type')}  {r.get('decision_date') or ''}"):
                    st.write(r["text"])
                    st.markdown(f"<span class='cite'>doc {r['document_id']} · offsets {r['offset_start']}–{r['offset_end']} · method {r.get('method')} · "
                                f"sparse {r.get('sparse_score', 0):.3f} · dense {r.get('dense_score', 0):.3f}"
                                + (f" · graph {r.get('graph_edge')}" if r.get('graph_edge') else "") + "</span>", unsafe_allow_html=True)
                    if r.get("source") == "client_private":
                        src = next((d for d in matter_documents(matter_id) if d["document_id"] == r["document_id"]), None)
                        if src:
                            try:
                                img, hl = render_pdf_highlight(matter_pdf(src["source_file"]), 1, r["text"][:120])
                                st.image(img, caption=f"Source page ({'highlighted' if hl else 'not highlighted'})", width="stretch")
                            except Exception as e:  # noqa: BLE001
                                st.warning(f"Could not render source page: {e}")
        elif not err:
            st.info("No permitted passage matched this question. Try another method or remove filters.")
    with st.expander("Filter demo: misleading word match and date cut-off"):
        st.caption("Compare results with the selected example's filters on and off.")
        if st.button("Run filter demo"):
            try:
                base = engine.search(query, "hybrid", {}, k=8)
                filt = engine.search(query, "hybrid", f, k=8)
                keep = {x["chunk_id"] for x in filt}
                rows = [{"rank_off": r["rank"], "document": r["document_id"], "type": r.get("document_type"),
                         "court": r.get("court") or "(missing)", "date": r.get("decision_date") or "(missing)",
                         "title": (r.get("title") or "")[:70], "kept_with_filters": r["chunk_id"] in keep} for r in base]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                meta = {}
                for c in engine.chunks:
                    meta.setdefault(c["document_id"], c)
                st.caption(f"Filters: {f or 'none'} · shown with filters: {len(filt)} · "
                           f"excluded from the unfiltered top 8: {sum(not r['kept_with_filters'] for r in rows)}.")
                st.caption(f"Records missing metadata: court {sum(not d.get('court') for d in meta.values())}, "
                           f"decision date {sum(not d.get('decision_date') for d in meta.values())}, "
                           f"document type {sum(not d.get('document_type') for d in meta.values())}.")
            except Exception as e:  # noqa: BLE001
                st.error(f"Filter comparison failed ({type(e).__name__}): {e}")

# ================================================================== RERANKING
elif screen == "Task 3 · Reranking":
    st.title("Task 3 · Reranking")
    st.caption("Both frozen rerankers receive the same Hybrid top-20 candidate pool. Evaluation references are used only for scoring.")
    engine = get_engine()
    qs = load_queries()
    qopts = {f"{q['query_id']} · {q['question'][:70]}": q for q in qs}
    if not qopts:
        st.error("No evaluation questions are available. Check the assignment retrieval data.")
        st.stop()
    picked = st.selectbox("Evaluation question", list(qopts), key="rerank_question")
    qobj = qopts[picked]
    question = st.text_area("Question", value=qobj["question"], height=80, key="rerank_query")
    query = question
    if qobj.get("input_type") == "petition" and question.strip() == qobj["question"].strip():
        query = petition_query(question)
        st.caption("Q10 uses the fixed petition-derived query context.")
    filters = {"court": qobj.get("court"), "decision_date_to": qobj.get("decision_date_to"),
               "document_type": qobj.get("document_type")}
    st.caption(f"Supplied filters: {filters} · graph off · up to 20 Hybrid candidates.")
    if st.button("Compare Hybrid and rerankers", type="primary", disabled=not question.strip()):
        try:
            candidates = engine.search(query, "hybrid", filters, k=20)
            if not candidates:
                st.info("No passages matched this question and its supplied filters.")
            else:
                orders = {"Hybrid baseline": candidates}
                for name, label in (("reranker_A_full", "Reranker A"), ("reranker_B_sparse_only", "Reranker B")):
                    model_path = ARTIFACTS / "models" / f"{name}.pkl"
                    if not model_path.is_file():
                        raise FileNotFoundError(f"Trained model is missing: {model_path}")
                    orders[label] = get_reranker(name).rerank(query, candidates, engine, top_k=5)
                st.caption(f"Shared candidate pool: {len(candidates)} passage(s). Showing each method's first five.")
                columns = st.columns(3)
                for column, (label, ranked) in zip(columns, orders.items()):
                    with column:
                        st.subheader(label)
                        for rank, result in enumerate(ranked[:5], start=1):
                            score = result.get("rerank_score", result.get("score", 0.0))
                            with st.expander(f"{rank}. {result.get('title', '')[:72]} · score {score:.4f}"):
                                st.write(result["text"])
                                st.caption(f"{result['document_id']} · offsets {result['offset_start']}–{result['offset_end']} · "
                                           f"Hybrid rank {result['rank']}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Reranker comparison failed ({type(e).__name__}): {e}")
    evaluation = load_json("reranker_eval.json")
    if evaluation:
        st.subheader("Ten-question evaluation")
        st.caption(f"Selected on held-out validation MRR@5: {evaluation['selected_config']}. "
                   "Public scores are reported for both models and do not select the winner.")
        metrics = evaluation["summary"]
        labels = {"hybrid": "Hybrid", "reranker_A_full": "Reranker A", "reranker_B_sparse_only": "Reranker B"}
        st.dataframe(pd.DataFrame([
            {"method": labels[name], "Recall@5": round(values["macro_recall@5"], 3),
             "MRR@5": round(values["macro_mrr@5"], 3)}
            for name, values in metrics.items()
        ]), hide_index=True, width="stretch")
        per_query = []
        for query_id, row in evaluation["eval_per_query"].items():
            per_query.append({
                "query": query_id,
                **{f"{labels[name]} R@5": round(row[name]["recall@5"], 2) for name in labels},
                **{f"{labels[name]} MRR@5": round(row[name]["mrr@5"], 2) for name in labels},
            })
        st.dataframe(pd.DataFrame(per_query), hide_index=True, width="stretch")
        st.caption(f"Training used {evaluation['data']['n_train_pairs']} checked pairs across "
                   f"{len(evaluation['data']['train_families'])} train families; validation held out "
                   f"{evaluation['data']['n_val_pairs']} pairs across {len(evaluation['data']['val_families'])} families.")

# ================================================================== CASE REVIEW
elif screen == "Task 4 · Client Work" and task4_section == "Matter review":
    st.title("Task 4 · Matter review")
    st.caption(CLIENT_NAMES[matter_id])
    docs = matter_documents(matter_id)
    if not docs:
        st.info("No documents are available for this matter.")
        st.stop()
    tab1, tab2, tab3, tab4 = st.tabs(["Document facts", "Compare documents", "Versions & links", "Claim check"])
    with tab1:
        fields = matter_fields(matter_id)
        if fields:
            df = pd.DataFrame(fields)
            df["value"] = df["value"].astype(str)
            st.dataframe(df[["document_id", "version_id", "field", "value", "page", "offset_start", "offset_end"]], width="stretch", hide_index=True)
        for d in docs:
            with st.expander(f"{d['logical_id']} · {d['version_id']} · {d['status']} · {d['pages']} page(s)"):
                st.text(d["text"][:1800])
                try:
                    img, _ = render_pdf_highlight(matter_pdf(d["source_file"]), 1, "")
                    st.image(img, caption=f"Original page from {d['source_file']}", width="stretch")
                except Exception as e:  # noqa: BLE001
                    st.warning(f"Could not render page: {e}")
    with tab2:
        st.markdown("Facts read dynamically from each PDF, aligned field by field. Different wording is flagged, not silently merged.")
        for row in compare_matters(matter_id):
            label = {"agree": "AGREE", "differ": "DIFFER / DISPUTED", "missing": "NOT PRESENT", "single_source": "SINGLE SOURCE"}[row["comparison"]]
            st.markdown(f"**{row['field'].replace('_',' ').title()}** — {label}")
            if row["anchors"]:
                adf = pd.DataFrame(row["anchors"])
                adf["value"] = adf["value"].astype(str)
                st.dataframe(adf[["document_id", "version_id", "value", "exact_text", "offset_start", "offset_end"]], hide_index=True, width="stretch")
            else:
                st.caption("No document in this matter states this field.")
    with tab3:
        for al in prefix_alignment(matter_id):
            st.markdown(f"**{al['logical_id']}**: {al['old_version']} ({al['old_status']}) → {al['new_version']} ({al['new_status']})")
            for ch in al["changes"]:
                st.markdown(f"- `{ch['op']}`: ~~{ch['old'] or '(nothing)'}~~ → **{ch['new'] or '(nothing)'}**")
        st.divider()
        st.markdown("**Old citation still opens the exact old copy** and points to the newer version.")
        d = st.selectbox("Document", sorted({x["logical_id"] for x in docs}))
        versions = sorted({x["version_id"] for x in docs if x["logical_id"] == d})
        v = st.selectbox("Cited version", versions)
        res = resolve_version(matter_id, d, v)
        if res.get("found"):
            st.code(res["text"][:700])
            msg = f"Resolved {d} @ {res['resolved_version']} · status: {res['status']} · source: {res['source_file']} · sha256 {res['sha256'][:12]}…"
            if res["newer_versions"]:
                st.warning(msg + f" · A newer version exists: {', '.join(res['newer_versions'])}. Open the old copy or the current copy.")
            else:
                st.success(msg + " · This is the current copy.")
    with tab4:
        claims = [c for c in load_claims() if c["matter_id"] == matter_id]
        if not claims:
            st.info("No claim checks belong to this client matter.")
        else:
            pick = st.selectbox("Claim", [f"{c['claim_id']} · {c['claim'][:80]}" for c in claims])
            claim = next(c for c in claims if pick.startswith(c["claim_id"]))
            st.markdown(f"**Claim:** {claim['claim']}")
            st.markdown(f"**Cited evidence:** `{json.dumps(claim['cited_evidence'], ensure_ascii=False)[:420]}`")
            if st.button("Verify against cited evidence", type="primary"):
                out = check_claim(claim, permitted_matter=matter_id)
                tone = {"supported": "ok", "blocked": "bad", "unsupported": "bad",
                        "needs_review": "notice"}.get(out["predicted_status"], "notice")
                st.markdown(f"<div class='{tone}'><b>{out['predicted_status'].upper()}</b> · {out['predicted_reference_status']}<br>{out['explanation']}</div>", unsafe_allow_html=True)
                checks_df = pd.DataFrame(out["checks"])
                if "detail" in checks_df:
                    checks_df["detail"] = checks_df["detail"].map(
                        lambda v: ", ".join(map(str, v)) if isinstance(v, (list, tuple, set))
                        else ("" if pd.isna(v) else str(v)))
                st.dataframe(checks_df, hide_index=True, width="stretch")
                for c in out["citations"]:
                    st.markdown(f"Verified quote: “{c['quote'][:300]}” — `{c['source_file']}` (v{c['resolved_version']})")
                    if c["source_file"] and c["source_file"].startswith("data/matters/"):
                        try:
                            img, _ = render_pdf_highlight(matter_pdf(c["source_file"]), 1, c["quote"][:80])
                            st.image(img, caption="Cited page, passage highlighted", width="stretch")
                        except Exception as e:  # noqa: BLE001
                            st.caption(f"Source page unavailable: {e}")
        with st.expander("Client isolation check"):
            st.caption("Run a scoped-search check to confirm another client's private passages stay excluded.")
            if st.button("Run isolation check"):
                try:
                    other = "matter-b" if matter_id == "matter-a" else "matter-a"
                    probe = isolation_probe(matter_id)
                    leaked = [r for r in probe if r.get("source") == "client_private" and r.get("matter_id") != matter_id]
                    st.markdown(
                        f"<div class='{'ok' if not leaked else 'bad'}'>"
                        f"{'No' if not leaked else len(leaked)} private passages from {CLIENT_NAMES[other]} "
                        "appear in this client's search results / cache.</div>",
                        unsafe_allow_html=True,
                    )
                except Exception as e:  # noqa: BLE001
                    st.error(f"Isolation check failed ({type(e).__name__}): {e}")

# ================================================================== MEETINGS
elif screen == "Task 4 · Client Work":
    st.title("Task 4 · Meeting minutes")
    st.caption(CLIENT_NAMES[matter_id])
    if matter_id != "matter-a":
        st.markdown("<div class='notice'>This client folder has no meeting transcripts or minutes. Client A's meeting and its outputs are not visible here.</div>", unsafe_allow_html=True)
    else:
        meetings = load_split("public_eval")
        by_id = {m["meeting_id"]: m for m in meetings}
        if not by_id:
            st.info("No meeting transcripts are available in this workspace.")
        else:
            mopts = {k: v for k, v in by_id.items() if v.get("source_file", "").endswith("client_a_meeting.txt") or "matter-a" in k}
            options = mopts or by_id
            pick = st.selectbox("Meeting", list(options))
            meeting = options[pick]
            st.caption(f"Source: `{meeting['source_file']}` · {len(meeting['spans'])} semantic spans")
            if st.button("Classify spans and generate minutes", type="primary"):
                try:
                    clf = get_classifier()
                    preds = predict_meeting(meeting, clf)
                    minutes = generate_minutes(meeting, preds)
                    st.session_state["minutes"] = minutes
                    st.session_state["minutes_pick"] = pick
                    st.session_state["pred_rows"] = [{"turn": p["turn_id"], "speaker": p["speaker"], "predicted_role": p["pred"], "confidence": round(p["confidence"], 2), "text": p["text"]} for p in preds]
                    cache = ARTIFACTS / "cache" / f"minutes_{matter_id}_{meeting['meeting_id']}.json"
                    cache.write_text(json.dumps({"meeting_id": meeting["meeting_id"], "matter_id": matter_id, "minutes": minutes,
                                                 "predictions": st.session_state["pred_rows"]}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
                except Exception as e:  # noqa: BLE001
                    st.error(f"Role classification failed ({type(e).__name__}): {e}")
            if st.session_state.get("minutes") and st.session_state.get("minutes_pick") == pick:
                st.dataframe(pd.DataFrame(st.session_state["pred_rows"]), hide_index=True, width="stretch")
                st.subheader("Client A minutes")
                st.markdown(st.session_state["minutes"])
                st.download_button("Download minutes (.md)", st.session_state["minutes"], file_name=f"{pick}_minutes.md", mime="text/markdown")
            else:
                st.info("Run the classifier to create role-labelled minutes.")
            with st.expander("Transcript"):
                st.text(meeting["transcript"][:3500])
            with st.expander("Filed documents for this client"):
                for d in matter_documents("matter-a"):
                    st.markdown(f"- `{d['document_id']}` · {d['version_id']} · {d['status']}")

# ================================================================== DOCUMENTS
elif screen == "Task 1 · Documents":
    st.title("Task 1 · Document Processing")
    st.caption("Only the assigned sample pages and the selected client's PDFs are extracted here.")
    try:
        manifest = load_required_inputs()
    except (OSError, json.JSONDecodeError) as e:
        st.error(f"Could not read the assignment input manifest ({type(e).__name__}): {e}")
        st.stop()

    pdfs = sorted(RAW_PDFS_DIR.glob("*.pdf"))
    assigned_files = {}
    missing_files = []
    for sample in manifest["pdf_processing_samples"]:
        path = PACK / sample["path"]
        label = f"Public sample · {Path(sample['path']).name} · page {', '.join(map(str, sample['pages']))}"
        if path.is_file():
            assigned_files[label] = {
                "path": path, "pages": sample["pages"], "language": sample.get("language", "en"),
                "force_ocr": sample.get("mode") == "ocr",
            }
        else:
            missing_files.append(str(path))
    client_key = "client_a" if matter_id == "matter-a" else "client_b"
    for relative_path in manifest["client_files"][client_key]:
        path = PACK / relative_path
        label = f"{CLIENT_NAMES[matter_id]} · {Path(relative_path).name} · page 1"
        if path.is_file():
            assigned_files[label] = {"path": path, "pages": [1], "language": "en", "force_ocr": False}
        else:
            missing_files.append(str(path))
    st.caption(f"Assigned public sample pages: {len(manifest['pdf_processing_samples'])} · "
               f"Client PDFs available for {CLIENT_NAMES[matter_id]} only.")
    with st.expander("Extraction rules from the assignment"):
        st.caption(manifest["pdf_processing_policy"])
    if missing_files:
        st.error("Required assignment PDF(s) are missing: " + ", ".join(missing_files))
    if not assigned_files:
        st.info("No assigned PDFs are available for processing.")
    else:
        pick = st.selectbox("Assigned PDF", list(assigned_files))
        selection = assigned_files[pick]
        p = selection["path"]
        pages = selection["pages"]
        force_ocr = st.toggle("Force OCR for selected page(s)", value=selection["force_ocr"])
        try:
            info = extract_pdf_pages(p, pages, ocr_language=selection["language"], force_ocr=force_ocr)
            methods = ", ".join(dict.fromkeys(pg["method"] for pg in info["pages"]))
            c1, c2, c3 = st.columns(3)
            c1.metric("Pages", info["page_count"])
            c2.metric("Processed page(s)", ", ".join(map(str, pages)))
            c3.metric("Extraction method", methods)
            for pg in info["pages"]:
                st.subheader(f"PDF page {pg['page']}")
                st.text_area(f"Extracted text · page {pg['page']}", pg["text"][:3000], height=180,
                             key=f"extract_{p.name}_{pg['page']}")
                if pg["method"] == "native" and looks_garbled(pg["text"]):
                    st.warning("Native Devanagari text looks garbled — OCR is recommended.")
                ents = extract_entities(pg["text"])
                if ents:
                    cols = ["type", "text", "value", "start", "end", "negated"] if any("negated" in e for e in ents) else ["type", "text", "start", "end"]
                    edf = pd.DataFrame(ents).reindex(columns=cols).astype(object)
                    edf = edf.where(edf.notna(), "").astype(str)
                    st.dataframe(edf, hide_index=True, width="stretch")
                try:
                    img, _ = render_pdf_highlight(p, pg["page"], "")
                    st.image(img, caption=f"Source PDF page {pg['page']}", width="stretch")
                except Exception as e:  # noqa: BLE001
                    st.warning(f"Could not render the page preview ({type(e).__name__}): {e}")
        except ExtractionError as e:
            st.error(f"PDF extraction failed: {e}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Document processing failed ({type(e).__name__}): {e}")
    st.divider()
    st.subheader("Upload a PDF")
    up = st.file_uploader("PDF file", type=["pdf"])
    if up is not None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            upload_path = Path(tmp_dir) / "upload.pdf"
            upload_path.write_bytes(up.getvalue())
            try:
                inf = extract_pdf(upload_path)
                st.success(f"Extracted {inf['page_count']} page(s); page-1 method {inf['pages'][0]['method']}; {len(extract_entities(inf['text']))} entities.")
                dups = duplicate_report(tuple(str(x) for x in pdfs))
                same = [d for d in dups if d.get("sha256") == inf["sha256"]]
                if same:
                    st.info(f"Duplicate of `{Path(same[0]['path']).name}` (same original bytes) — reused, not indexed as a new record.")
                else:
                    st.caption("New content: no file in the pack has the same bytes.")
                st.text(inf["text"][:1500])
            except ExtractionError as e:
                st.error(f"Unreadable PDF: {e}. Nothing was indexed.")
            except Exception as e:  # noqa: BLE001
                st.error(f"Upload processing failed ({type(e).__name__}): {e}")
    st.divider()
    st.subheader("Duplicates")
    dups = duplicate_report(tuple(str(p) for p in pdfs))
    if dups:
        st.dataframe(pd.DataFrame([{"file": Path(d["path"]).name, "sha256": (d.get("sha256") or "")[:12], "duplicate_of": Path(d["duplicate_of"]).name if d.get("duplicate_of") else "", "matched_by": d.get("matched_by") or "", "reused": d.get("reused", False), "error": d.get("error") or ""} for d in dups]), hide_index=True, width="stretch")
    else:
        st.info("No files are available for duplicate checking.")
    st.subheader("Citation graph")
    g = get_graph()
    st.caption(f"{g['n_nodes']} nodes, {g['n_edges']} edges — {g['build_rule']}")
    nodes = pd.DataFrame(g.get("nodes", []))
    if not nodes.empty:
        st.dataframe(nodes.reindex(columns=["id", "title", "document_type", "degree"]), hide_index=True, width="stretch")
    else:
        st.info("No citation graph records are available.")

# ================================================================== RELIABILITY
else:
    st.title("Task 5 · Reliability & Evaluation")
    st.caption("Measured outcomes, scoped-data checks, and visible failure behavior.")
    with st.expander("Diagnostics & failure drill"):
        st.caption("Enable the toggle to simulate one dense failure on the next dense or hybrid search. It switches off automatically afterward.")
        st.toggle("Simulate preferred model unavailable",
                  value=st.session_state.get("simulate_model_down_value", False),
                  key="simulate_model_down_toggle")
        st.session_state["simulate_model_down_value"] = st.session_state["simulate_model_down_toggle"]
    se = load_json("search_eval.json")
    if se:
        st.subheader("Task 2 · Retrieval (Q01–Q10, top-5; Q10 uses petition-derived query)")
        answered = ["Q01", "Q02", "Q03", "Q04", "Q05", "Q06"]
        rows = []
        for m, v in se["summary"].items():
            r6 = [v["recall@5_by_query"][q] for q in answered]
            m6 = [v["mrr@5_by_query"][q] for q in answered]
            rows.append({"method": m, "macro Recall@5": round(v["macro_recall@5"], 3), "macro MRR@5": round(v["macro_mrr@5"], 3),
                         "Recall@5 (6 answered)": round(sum(r6) / 6, 3), "MRR@5 (6 answered)": round(sum(m6) / 6, 3)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        per = []
        for qid, row in se["per_query"].items():
            per.append({"query": qid, **{f"{m} R@5": round(row[m]["recall@5"], 2) for m in ("sparse", "dense", "hybrid")},
                        **{f"{m} MRR@5": round(row[m]["mrr@5"], 2) for m in ("sparse", "dense", "hybrid")}})
        st.dataframe(pd.DataFrame(per), hide_index=True, width="stretch")
        gr = se["graph"]
        st.markdown(f"**Graph off vs on (Hybrid fixed, {', '.join(gr['summary']['tests'])}):** Recall@5 {gr['summary']['graph_off_recall@5']:.3f} → {gr['summary']['graph_on_recall@5']:.3f}; "
                    f"MRR@5 {gr['summary']['graph_off_mrr@5']:.3f} → {gr['summary']['graph_on_mrr@5']:.3f}. Graph links did not help on this small sample — see REPORT.md.")
    rr = load_json("reranker_eval.json")
    if rr:
        st.subheader("Task 3 · Reranker (frozen, trained on candidate-created pairs only)")
        st.caption(f"Train: {rr['data']['n_train_pairs']} pairs / {len(rr['data']['train_families'])} train families; validation: {rr['data']['n_val_pairs']} pairs / {len(rr['data']['val_families'])} held-out families; selected on validation: {rr['selected_config']}.")
        rows = [{"model": m, **{k: round(v, 3) for k, v in rr["summary"][m].items()}} for m in rr["summary"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        for name, v in rr["validation"].items():
            st.caption(f"{name}: val MRR@5 {v.get('mrr@5_per_question', 0):.2f} (selection metric), val Recall@3 {v['recall@3_per_question']:.2f}, val F1 {v['f1']:.3f}")
    mine = load_json("meeting_eval.json")
    if mine:
        st.subheader("Task 4 · Meeting role classifier (held-out public_eval spans)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Initial baseline macro-F1", f"{mine['initial_baseline']['eval_macro_f1']:.3f}")
        c2.metric("Fine-tuned macro-F1", f"{mine['eval_macro_f1']:.3f}")
        c3.metric("Fine-tuned accuracy", f"{mine['eval_accuracy']:.3f}")
        st.dataframe(pd.DataFrame([{"label": k, **{kk: round(vv, 2) for kk, vv in v.items()}} for k, v in mine["per_label"].items()]), hide_index=True, width="stretch")
        st.caption(f"Model {Path(mine['model_name']).name} · epochs {mine['epochs']} · lr {mine['lr']} · batch {mine['batch_size']} · max_len {mine.get('max_len')} · class weighting {mine.get('class_weighting')} · n_eval {mine['n_eval']}")
    ce = load_json("claim_predictions.json")
    if ce:
        st.subheader("Task 4 · Claim checks (9 public cases, permitted matter = Client A)")
        st.metric("Binary accuracy", f"{ce['correct']}/{ce['n']}")
        st.dataframe(pd.DataFrame(ce["rows"])[["claim_id", "reference_status", "predicted_reference_status", "predicted_status", "correct_binary", "explanation"]], hide_index=True, width="stretch")
    ex = load_json("extraction_eval.json")
    if ex:
        st.subheader("Task 1 · OCR and entities")
        rows = [{"document": k, "CER exact": round(v["cer_exact"], 4), "CER ws-normalised": round(v["cer_whitespace_normalised"], 4),
                 "amounts preserved": v["amounts_preserved"], "negation preserved": v["negation_preserved"]} for k, v in ex["ocr"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        e = ex["entities"]["overall"]
        st.caption(f"Checked entity sample: {ex['entities']['sample_pages']} pages · precision {e['precision']:.2f} · recall {e['recall']:.2f} · F1 {e['f1']:.2f} (TP {e['tp']}/{e['n_expected']})")
        st.markdown(f"Duplicate check: {len(ex['duplicates']['duplicate_groups'])} duplicate(s) found and reused. "
                    f"The corrupt-PDF drill raised **{ex['failure']['error_type']}**, as expected.")
    sc = load_json("scenario_checks_eval.json")
    if sc:
        st.subheader("Task 5 · Supplied scenario checks")
        st.metric("Scenarios passed", f"{sc['n_pass']}/{sc['n_checks']}")
        st.dataframe(pd.DataFrame(sc["checks"])[["id", "pass", "observed", "expected"]], hide_index=True, width="stretch")
    op = load_json("optimization_eval.json")
    if op:
        st.subheader("Task 5 · Optimisation (before → after)")
        mem = op.get("memory_mb", {})
        st.dataframe(pd.DataFrame([
            {"measure": "Hybrid query (ms)", "before": "cold index and BM25 build", "after": f"{op['hybrid_query_seconds']['median_warm_10'] * 1000:.0f} ms warm median"},
            {"measure": "Client-scoped query (ms)", "before": "BM25 rebuilt per call (~668 ms)", "after": f"{op['client_scoped_query_seconds']['median_warm_10'] * 1000:.0f} ms warm median"},
            {"measure": "OCR repeat page (s)", "before": "10-25 s first OCR", "after": f"{op['ocr_cache_seconds']['cached_call'] * 1000:.1f} ms cached"},
            {"measure": "Dense index load (s)", "before": "276 s one-time encode", "after": f"{op['dense_index']['cached_load_seconds']} s cached load"},
            {"measure": "Peak memory (MB, RSS)", "before": f"{mem.get('peak_rss_at_start')} MB before models", "after": f"{mem.get('peak_rss_after_index_load')} MB after index and queries; embeddings {mem.get('embedding_array_mb')} MB"},
        ]), hide_index=True, width="stretch")
        st.caption(op.get("notes", ""))
    st.divider()
    st.markdown("Artifacts: `artifacts/search_eval.json`, `artifacts/reranker_eval.json`, `artifacts/meeting_eval.json`, `artifacts/claim_predictions.json`, `artifacts/extraction_eval.json`, `artifacts/q10_answers.json`, `artifacts/relevance_pairs.json`.")
