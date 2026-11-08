"""Inspect failed cases in eval_dev_full_20261108_141100.jsonl."""
import json
from pathlib import Path

p = Path("data/evaluation/results/eval_dev_full_20261108_141100.jsonl")
for line in p.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    cid = r.get("case_id")
    if cid in ("BENCH-JAY-007", "BENCH-JAY-008"):
        print("=" * 60)
        print(f"CASE: {cid} ({r.get('scheme')})")
        print("execution_status:   ", r.get("execution_status"))
        print("claim_mapping_status:", r.get("claim_mapping_status"))
        print("error_type:         ", r.get("error_type"))
        print("error_message:      ", r.get("error_message"))
        print("Extracted Claims:")
        for c in r.get("extracted_claims", []):
            print(f"  - text:   {c.get('claim_text')}")
            print(f"    status: {c.get('status')}")
            print(f"    error:  {c.get('error_message')}")
            print(f"    evidence_count: {c.get('evidence_count')}")

