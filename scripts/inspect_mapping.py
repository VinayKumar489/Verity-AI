"""Inspect mapping_res in BENCH-JAY-007 and 008."""
import json
from pathlib import Path

p = Path("data/evaluation/results/eval_dev_full_20261108_141100.jsonl")
for line in p.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    cid = r.get("case_id")
    if cid in ("BENCH-JAY-007", "BENCH-JAY-008"):
        print("=" * 60)
        print(f"CASE: {cid}")
        print("predicted_category:        ", r.get("predicted_category"))
        print("overall_decision_category: ", r.get("overall_decision_category"))
        print("claim_mapping:             ", json.dumps(r.get("claim_mapping"), indent=2))

