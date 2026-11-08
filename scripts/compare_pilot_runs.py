"""Compare original pilot run vs Step 9.3.2 synchronized run."""
import json
from pathlib import Path

old_file = Path("data/evaluation/results/eval_dev_20261108_053602.jsonl")
new_file = Path("data/evaluation/results/eval_dev_step932_20261108_133138.jsonl")

with open(old_file, "r", encoding="utf-8") as f:
    old_cases = {json.loads(line)["case_id"]: json.loads(line) for line in f if line.strip()}

with open(new_file, "r", encoding="utf-8") as f:
    new_cases = {json.loads(line)["case_id"]: json.loads(line) for line in f if line.strip()}

print(f"Old run cases: {len(old_cases)}")
print(f"New run cases: {len(new_cases)}")
print("=" * 80)

case_ids = ["BENCH-CSS-001", "BENCH-JAY-001", "BENCH-PMA-001", "BENCH-PMK-001", "BENCH-PMU-001"]

for cid in case_ids:
    o = old_cases.get(cid, {})
    n = new_cases.get(cid, {})
    gold = n.get("expected_category") or o.get("expected_category")
    scheme = n.get("scheme") or o.get("scheme")
    claim_text = n.get("input_claim") or o.get("input_claim") or ""

    print(f"\n{'='*70}")
    print(f"Case ID: {cid} | Scheme: {scheme}")
    print(f"Input Claim: {claim_text}")
    print(f"Expected (Gold) Category: {gold}")
    print(f"  [OLD Run 20261108_053602]")
    print(f"    Predicted:         {o.get('predicted_category')}")
    print(f"    Decision Strength: {o.get('decision_strength')}")
    print(f"    Execution Status:  {o.get('execution_status')}")
    print(f"    Mapping Status:    {o.get('claim_mapping_status')}")
    print(f"    Reasons:           {o.get('decision_reasons')}")
    print(f"    Extracted Claims:  {len(o.get('extracted_claims', []))}")

    print(f"  [NEW Run 20261108_133138 (Step 9.3.2)]")
    print(f"    Predicted:         {n.get('predicted_category')}")
    print(f"    Decision Strength: {n.get('decision_strength')}")
    print(f"    Execution Status:  {n.get('execution_status')}")
    print(f"    Mapping Status:    {n.get('claim_mapping_status')}")
    print(f"    Reasons:           {n.get('decision_reasons')}")
    print(f"    Extracted Claims:  {len(n.get('extracted_claims', []))}")
