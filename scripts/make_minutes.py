"""Generate Client A minutes from the trained classifier's predicted roles."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vaidh.config import ARTIFACTS
from vaidh.meetings import RoleClassifier, generate_minutes, load_split, predict_meeting


def main():
    meeting = next(m for m in load_split("public_eval") if m["source_file"].endswith("client_a_meeting.txt"))
    preds = predict_meeting(meeting, RoleClassifier())
    minutes = generate_minutes(meeting, preds)
    (ARTIFACTS / "client_a_minutes.md").write_text(minutes, encoding="utf-8")
    (ARTIFACTS / "client_a_minutes.json").write_text(json.dumps({
        "meeting_id": meeting["meeting_id"], "matter_id": "matter-a",
        "source": "predicted roles only (classifier metrics in artifacts/meeting_eval.json)",
        "predictions": [{"turn_id": p["turn_id"], "speaker": p["speaker"], "predicted_role": p["pred"],
                         "confidence": round(p["confidence"], 3), "text": p["text"]} for p in preds],
    }, indent=1, ensure_ascii=False))
    print("minutes written:", len(preds), "spans;", dict(Counter(p["pred"] for p in preds)))
    print(minutes[:700])


if __name__ == "__main__":
    main()
