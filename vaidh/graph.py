"""Small citation graph over 10-15 public-corpus records, built from text only.

Nodes: supplied statute extracts + judgments that cite them or cite each other.
Edges: (judgment -> statute, cited sections) and (judgment -> judgment, party-name citation).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .config import ARTIFACTS
from .corpus import load_documents

SECTION_RE = re.compile(r"\b(?:section|sec\.?|s\.)\s*([0-9]{1,2}[A-Za-z]?)\b", re.I)

STATUTE_ACTS = {
    "statute-contract-extract": (r"contract\s+act", ["Contract Act"]),
    "statute-arbitration-extract": (r"arbitration\s+and\s+conciliation\s+act|arbitration\s+act|arbitration\s+&\s+conciliation", ["Arbitration Act"]),
    "statute-limitation-extract": (r"limitation\s+act", ["Limitation Act"]),
}


GENERIC_FIRST = {"state", "union", "commissioner", "collector", "municipal", "municipality", "board", "indian",
                 "central", "government", "revenue", "income", "sales", "excise", "customs", "management", "general",
                 "new", "delhi", "the", "and", "assistant", "deputy", "chief", "superintendent", "regional", "provident"}


def _short_name(title: str) -> str:
    t = re.sub(r"\s+", " ", title).strip()
    t = re.split(r"\s+(?:vs\.?|v\.?)\s+", t, flags=re.I)[0]
    words = t.split()
    if len(words) < 2 or words[0].lower().strip(".,") in GENERIC_FIRST:
        return ""
    return " ".join(words[:3])


def _statute_sections(text: str) -> set[str]:
    return {m.group(1) for m in re.finditer(r"(?m)^\s*([0-9]{1,3})\.\s+[A-Z(]", text)}


def build_graph(max_nodes: int = 14) -> dict:
    docs = load_documents()
    by_id = {d["document_id"]: d for d in docs}
    statute_ids = [s for s in STATUTE_ACTS if s in by_id]
    present = {sid: _statute_sections(by_id[sid]["text"]) for sid in statute_ids}
    edges, mentions = [], {}
    for d in docs:
        if d["document_type"] != "judgment":
            continue
        low = d["text"].lower()
        all_sec = [m.group(1).upper() for m in SECTION_RE.finditer(d["text"])]
        secs = set(all_sec)
        m, weight = {}, 0
        for sid, (pat, _) in STATUTE_ACTS.items():
            occurrences = len(re.findall(pat, low))
            if occurrences and secs:
                m[sid] = sorted(secs, key=lambda x: (-all_sec.count(x), x))[:8]
                weight += occurrences * 3 + sum(all_sec.count(x) for x in m[sid])
        cites = []
        for other in docs:
            if other["document_id"] == d["document_id"] or other["document_type"] != "judgment":
                continue
            name = _short_name(other["title"])
            if len(name.split()) >= 2 and name.lower() in low and name.lower() not in d["title"].lower():
                cites.append(other["document_id"])
        mentions[d["document_id"]] = {"statutes": m, "cites": cites, "degree": weight + 2 * len(cites)}
    incoming = {}
    for jid, m in mentions.items():
        for oid in m["cites"]:
            incoming[oid] = incoming.get(oid, 0) + 1
    for did, m in mentions.items():
        m["degree"] += 2 * incoming.get(did, 0)
    ranked = sorted(mentions, key=lambda k: (-mentions[k]["degree"], k))
    chosen = ranked[: max(1, max_nodes - len(statute_ids))]
    chosen_set = set(chosen)
    node_ids = statute_ids + chosen
    for jid in chosen:
        for sid, secs in mentions[jid]["statutes"].items():
            edges.append({"source": jid, "target": sid, "type": "cites_statute", "sections": secs})
        for oid in mentions[jid]["cites"]:
            if oid in chosen_set:
                edges.append({"source": jid, "target": oid, "type": "cites_case"})
    incident: dict[str, int] = {}
    for e in edges:
        incident[e["source"]] = incident.get(e["source"], 0) + 1
        incident[e["target"]] = incident.get(e["target"], 0) + 1
    nodes = []
    for nid in node_ids:
        d = by_id[nid]
        nodes.append({"id": nid, "title": d["title"], "document_type": d["document_type"],
                      "decision_date": d.get("decision_date"),
                      "degree": mentions[nid]["degree"] if nid in mentions else incident.get(nid, 0),
                      "sections_in_extract": sorted(present.get(nid, []), key=int)})
    graph = {"nodes": nodes, "edges": edges, "n_nodes": len(nodes), "n_edges": len(edges),
             "build_rule": "statute extracts plus top judgments by citations to sections present in those extracts and party-name citations"}
    (ARTIFACTS / "citation_graph.json").write_text(json.dumps(graph, indent=1), encoding="utf-8")
    return graph


def neighbors(graph: dict, node_id: str) -> list[dict]:
    out = []
    for e in graph["edges"]:
        if e["source"] == node_id:
            out.append({"node": e["target"], "type": e["type"], "sections": e.get("sections", [])})
        elif e["target"] == node_id:
            out.append({"node": e["source"], "type": e["type"], "sections": e.get("sections", [])})
    return out


def graph_expand(engine, query: str, seeds: list[dict], graph: dict, k: int = 5, bonus: float = 0.25,
                 seed_n: int = 5) -> list[dict]:
    """Graph-on re-ranking of the SAME hybrid top-20 candidate pool (no new chunks).

    Candidates from a record linked to one of the top-`seed_n` results receive
    bonus * parent_rrf, where parent_rrf is the linking seed's RRF score."""
    if not seeds:
        return []
    base = {r["chunk_id"]: 1.0 / (60 + r["rank"]) for r in seeds}
    linked = {}
    for r in seeds[:seed_n]:
        doc = r.get("document_id")
        if not doc:
            continue
        for nb in neighbors(graph, doc):
            for c in seeds:
                if c["document_id"] == nb["node"] and c["document_id"] != doc:
                    linked[c["chunk_id"]] = (max(linked.get(c["chunk_id"], (0.0, ""))[0], base[r["chunk_id"]]),
                                             f"via {doc} ({nb['type']})")
    scored = []
    for r in seeds:
        c = dict(r)
        b, edge = linked.get(c["chunk_id"], (0.0, ""))
        c["score"] = base[c["chunk_id"]] + bonus * b
        if b > 0:
            c["graph_edge"] = edge
        scored.append(c)
    scored.sort(key=lambda c: -c["score"])
    for i, c in enumerate(scored[:k], start=1):
        c["rank"] = i
    return scored[:k]
