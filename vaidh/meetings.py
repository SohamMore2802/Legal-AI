"""Meeting span classification (fine-tuned compact transformer) and minutes generation."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .config import ARTIFACTS, MEETINGS_DIR

_local_model = Path(__file__).resolve().parents[1] / "artifacts" / "models" / "bert-mini"
MODEL_NAME = os.environ.get("VAIDH_MEETING_MODEL", str(_local_model) if _local_model.exists() else "distilbert-base-uncased")
MODEL_DIR = ARTIFACTS / "models" / "meeting-classifier"
MAX_LEN = 96


def load_label_definitions() -> tuple[list[str], dict[str, int]]:
    schema_path = MEETINGS_DIR / "label_schema.json"
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Meeting label schema not found at {schema_path}; install the authorized assignment pack."
        ) from exc
    labels = [label["name"] for label in schema["labels"]]
    return labels, {name: index for index, name in enumerate(labels)}


def load_split(name: str) -> list[dict]:
    rows = [json.loads(l) for l in open(MEETINGS_DIR / f"{name}.jsonl", encoding="utf-8") if l.strip()]
    for r in rows:
        path = MEETINGS_DIR.parent.parent / r["source_file"]
        r["transcript"] = path.read_text(encoding="utf-8") if path.exists() else ""
    return rows


def parse_turns(transcript: str) -> list[dict]:
    """Return turns [{turn_id, speaker, text, start, end}] from '[M01] Name: text' lines."""
    pattern = re.compile(r"\[(M\d+)\]\s*([^:\n]+):\s*")
    matches = list(pattern.finditer(transcript))
    turns = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(transcript)
        turns.append({"turn_id": m.group(1), "speaker": m.group(2).strip(),
                      "text": transcript[m.end():end].strip(), "start": m.start(), "end": end})
    return turns


def span_examples(meeting: dict) -> list[dict]:
    """Shared context rule (identical before and after fine-tuning): the span text
    preceded by its speaker and the previous turn's text (bounded to 60 tokens)."""
    turns = parse_turns(meeting["transcript"])
    by_id = {t["turn_id"]: t for t in turns}
    order = [t["turn_id"] for t in turns]
    out = []
    for s in meeting["spans"]:
        t = by_id.get(s["turn_id"], {"speaker": s.get("speaker", ""), "text": "", "turn_id": s["turn_id"]})
        idx = order.index(s["turn_id"]) if s["turn_id"] in order else -1
        prev_text = ""
        if idx > 0:
            pt = by_id[order[idx - 1]]
            prev_text = " ".join(pt["text"].split()[:60])
        context = f"{t['speaker']} says: {s['text']}"
        if prev_text:
            context += f" [previous turn: {prev_text}]"
        out.append({"span_id": s["span_id"], "turn_id": s["turn_id"], "speaker": t["speaker"],
                    "text": s["text"], "offset_start": s["offset_start"], "offset_end": s["offset_end"],
                    "label": s["label"], "context": context, "meeting_id": meeting["meeting_id"]})
    return out


def all_examples(split: str) -> list[dict]:
    exs = []
    for m in load_split(split):
        exs.extend(span_examples(m))
    return exs


def _tokenize(tokenizer, examples):
    enc = tokenizer([e["context"] for e in examples], truncation=True, max_length=MAX_LEN, padding="max_length")
    return enc


def train_and_evaluate(epochs: int = 4, lr: float = 5e-5, batch_size: int = 48, seed: int = 42,
                       model_name: str = MODEL_NAME, log_path: Path | None = None, class_weighting: bool = False) -> dict:
    import numpy as np
    import torch
    from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    labels, label2id = load_label_definitions()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(os.cpu_count() or 4)

    train_ex, dev_ex, eval_ex = all_examples("train"), all_examples("dev"), all_examples("public_eval")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels),
                                                               id2label={i: n for i, n in enumerate(labels)},
                                                               label2id=label2id)

    def make_loader(exs, shuffle=False):
        enc = _tokenize(tok, exs)
        ds = TensorDataset(torch.tensor(enc["input_ids"]), torch.tensor(enc["attention_mask"]),
                           torch.tensor([label2id[e["label"]] for e in exs]))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    def predict(model_, exs, bs=64):
        model_.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(exs), bs):
                batch = exs[i:i + bs]
                enc = tok([e["context"] for e in batch], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
                logits = model_(**enc).logits
                preds.extend(logits.argmax(-1).tolist())
        return preds

    logs = []
    # Initial baseline: pretrained encoder with its randomly initialised classification head (not fine-tuned).
    init_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels),
                                                                    id2label={i: n for i, n in enumerate(labels)},
                                                                    label2id=label2id)
    init_preds = predict(init_model, eval_ex)
    init_gold = [label2id[e["label"]] for e in eval_ex]
    ip, ir, if1, isup = precision_recall_fscore_support(init_gold, init_preds, labels=list(range(len(labels))), zero_division=0)
    initial_frozen = {
        "stage": "initial_baseline (untrained classification head, before fine-tuning)",
        "eval_macro_f1": float(f1_score(init_gold, init_preds, average="macro")),
        "eval_accuracy": float(np.mean(np.array(init_preds) == np.array(init_gold))),
        "per_label": {labels[i]: {"precision": float(ip[i]), "recall": float(ir[i]), "f1": float(if1[i]), "support": int(isup[i])}
                      for i in range(len(labels))},
    }
    logs.append({k: initial_frozen[k] for k in ("stage", "eval_macro_f1", "eval_accuracy")})
    del init_model

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * (len(train_ex) // batch_size + 1)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    loader = make_loader(train_ex, shuffle=True)
    criterion = torch.nn.CrossEntropyLoss()
    if class_weighting:
        from collections import Counter

        counts = Counter(label2id[e["label"]] for e in train_ex)
        w = torch.tensor([((len(train_ex) / (len(labels) * max(1, counts[i]))) ** 0.5) for i in range(len(labels))], dtype=torch.float)
        criterion = torch.nn.CrossEntropyLoss(weight=w)
    best = {"dev_macro_f1": -1}
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, mask, y in loader:
            opt.zero_grad()
            out = model(input_ids=ids, attention_mask=mask)
            loss = criterion(out.logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += float(loss) * len(y)
        dev_pred = predict(model, dev_ex)
        dev_gold = [label2id[e["label"]] for e in dev_ex]
        dev_f1 = float(f1_score(dev_gold, dev_pred, average="macro"))
        entry = {"stage": f"epoch_{ep}", "train_loss": total_loss / len(train_ex),
                 "dev_macro_f1": dev_f1, "dev_accuracy": float(np.mean(np.array(dev_pred) == np.array(dev_gold)))}
        logs.append(entry)
        print("epoch", ep, entry, flush=True)
        if dev_f1 > best["dev_macro_f1"]:
            best = {"dev_macro_f1": dev_f1, "epoch": ep}
            model.save_pretrained(MODEL_DIR)
            tok.save_pretrained(MODEL_DIR)
    # Final evaluation on held-out public_eval using the selected checkpoint
    best_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    eval_pred = predict(best_model, eval_ex)
    eval_gold = [label2id[e["label"]] for e in eval_ex]
    macro = float(f1_score(eval_gold, eval_pred, average="macro"))
    p, r, f, sup = precision_recall_fscore_support(eval_gold, eval_pred, labels=list(range(len(labels))), zero_division=0)
    per_label = {labels[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(sup[i])} for i in range(len(labels))}
    cm = confusion_matrix(eval_gold, eval_pred, labels=list(range(len(labels)))).tolist()
    errors = [{"text": e["text"], "gold": e["label"], "pred": labels[pr], "context": e["context"][:240]}
              for e, pr in zip(eval_ex, eval_pred) if pr != label2id[e["label"]]]
    result = {"model_name": model_name, "epochs": epochs, "lr": lr, "batch_size": batch_size, "seed": seed,
              "class_weighting": class_weighting, "max_len": MAX_LEN,
              "n_train": len(train_ex), "n_dev": len(dev_ex), "n_eval": len(eval_ex),
              "selected_epoch": best.get("epoch"), "dev_macro_f1": best.get("dev_macro_f1"),
              "eval_macro_f1": macro, "eval_accuracy": float(np.mean(np.array(eval_pred) == np.array(eval_gold))),
              "initial_frozen": initial_frozen, "initial_baseline": logs[0], "logs": logs, "per_label": per_label,
              "confusion_matrix": cm, "labels": labels, "error_examples": errors[:60]}
    (ARTIFACTS / "meeting_eval.json").write_text(json.dumps(result, indent=1))
    with open(ARTIFACTS / "meeting_predictions.jsonl", "w") as f:
        for e, pr in zip(eval_ex, eval_pred):
            f.write(json.dumps({"meeting_id": e["meeting_id"], "span_id": e["span_id"], "turn_id": e["turn_id"],
                                "text": e["text"], "gold": e["label"], "pred": labels[pr],
                                "offset_start": e["offset_start"], "offset_end": e["offset_end"]}) + "\n")
    return result


class RoleClassifier:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        self._loaded = None

    @property
    def loaded(self):
        if self._loaded is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.model_dir)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            model.eval()
            self._loaded = (tok, model)
        return self._loaded

    def predict_spans(self, spans: list[dict], batch_size: int = 32) -> list[dict]:
        import torch

        labels, _ = load_label_definitions()
        tok, model = self.loaded
        out = []
        with torch.no_grad():
            for i in range(0, len(spans), batch_size):
                batch = spans[i:i + batch_size]
                enc = tok([s["context"] for s in batch], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
                logits = model(**enc).logits
                probs = torch.softmax(logits, dim=-1)
                for s, pr in zip(batch, probs):
                    idx = int(pr.argmax())
                    out.append(dict(s, pred=labels[idx], confidence=float(pr[idx])))
        return out


def predict_meeting(meeting: dict, classifier: RoleClassifier | None = None) -> list[dict]:
    classifier = classifier or RoleClassifier()
    return classifier.predict_spans(span_examples(meeting))


# ------------------------------------------------------------------ minutes
MINUTE_SECTIONS = [
    ("DECISION", "Decisions recorded"), ("ACTION_ITEM", "Action items"),
    ("DEADLINE", "Deadlines"), ("SCHEDULED_EVENT", "Scheduled events"),
    ("RISK", "Risks and cautions"), ("OPEN_QUESTION", "Open questions"),
    ("RECOMMENDATION", "Recommendations"), ("DOCUMENT_STATUS", "Document status"),
    ("LEGAL_REFERENCE", "Legal references"), ("LEGAL_INTERPRETATION", "Legal interpretation"),
    ("FACT", "Facts and accounts (as stated by speakers)"), ("OTHER", "Other notes"),
]


MONTH_DATE = re.compile(r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b")


def _action_fields(text: str, speaker: str, turn_text: str, speakers: list[str]) -> tuple[str, str]:
    """Responsible person and deadline only when stated in the text; otherwise 'not stated'."""
    named = [s for s in speakers if re.search(rf"\b{re.escape(s)}\b", text)]
    if re.search(r"\bI\s+(?:will|accept|shall|am going to)\b|\bI'll\b", text):
        responsible = speaker
    elif named:
        responsible = named[0]
    else:
        responsible = "not stated"
    m = re.search(r"\bby\s+" + MONTH_DATE.pattern, text) or MONTH_DATE.search(text)
    deadline = m.group(m.lastindex or 1) if m else (MONTH_DATE.search(turn_text).group(1) if MONTH_DATE.search(turn_text) else "not stated")
    return responsible, deadline


def generate_minutes(meeting: dict, predictions: list[dict]) -> str:
    """Minutes built only from the classifier's predicted roles (never gold labels)."""
    turns = parse_turns(meeting["transcript"])
    turn_speaker = {t["turn_id"]: t["speaker"] for t in turns}
    turn_text = {t["turn_id"]: t["text"] for t in turns}
    speakers = list(dict.fromkeys(t["speaker"] for t in turns))
    date = meeting.get("meeting_date", "")
    lines = [f"# Meeting minutes — {meeting['meeting_id']}", "",
             f"Date: {date}. Source: `{meeting['source_file']}` ({len(predictions)} classified spans).", ""]
    lines.append("> Roles below are predicted by the local classifier; quoted text is what a speaker said, not a court finding. "
                 "Each item names its transcript turn (turn ID · speaker · classifier confidence); responsible person and deadline are given only when stated, otherwise \"not stated\".")
    lines.append("")
    for label, title in MINUTE_SECTIONS:
        items = [p for p in predictions if p["pred"] == label]
        if not items:
            continue
        lines.append(f"## {title} ({len(items)})")
        for p in items:
            speaker = turn_speaker.get(p["turn_id"], p.get("speaker", ""))
            src = f"[{p['turn_id']} · {speaker} · {p['confidence']:.0%}]"
            revises = re.search(r"corrected|correction|original|cancel|supersed|withdraw|revok", p["text"], re.I)
            if label == "ACTION_ITEM":
                resp, due = _action_fields(p["text"], speaker, turn_text.get(p["turn_id"], ""), speakers)
                tag = "**Revises an earlier copy or decision.** " if revises else ""
                lines.append(f"- **Responsible:** {resp} · **Deadline:** {due} · {tag}{p['text']} — source {src}")
            elif label == "RECOMMENDATION" and re.search(r"suggestion|not a commitment|propose|prefer|could we|proposal", p["text"], re.I):
                lines.append(f"- **Proposal for discussion — not an agreed action or task.** {p['text']} — source {src}")
            elif label == "DECISION" and revises:
                lines.append(f"- **Revises an earlier copy or decision.** {p['text']} — source {src}")
            else:
                lines.append(f"- **{speaker}** {src}: {p['text']}")
        lines.append("")
    return "\n".join(lines)
