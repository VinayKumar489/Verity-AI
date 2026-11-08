"""Print details of BENCH-JAY-007 and 008."""
import json
from pathlib import Path

p = Path("data/evaluation/results/eval_dev_full_20261108_141100.jsonl")
for line in p.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    cid = r.get("case_id")
    if cid in ("BENCH-JAY-007", "BENCH-JAY-008"):
        print("=" * 60)
        print("CASE:", cid)
        print("  Input:    ", r.get("input_claim"))
        print("  Gold:     ", r.get("expected_category"))
        print("  Predicted:", r.get("predicted_category"), "strength:", r.get("decision_strength"))
        print("  Match?    ", r.get("expected_category") == r.get("predicted_category"))
        print("  Reasons:  ", r.get("decision_reasons"))
