"""
scripts/audit_11_cases.py
Detailed trace audit of all 11 previous false-conflict cases.
"""
import json
from pathlib import Path

TARGET_CASES = [
    "BENCH-CSS-010",
    "BENCH-CSS-019",
    "BENCH-JAY-004",
    "BENCH-JAY-020",
    "BENCH-PMA-009",
    "BENCH-PMK-015",
    "BENCH-PMK-016",
    "BENCH-PMU-003",
    "BENCH-PMU-005",
    "BENCH-PMU-013",
    "BENCH-PMU-015",
]

# Load benchmark
bench = {}
with open("data/evaluation/benchmark_dataset.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["case_id"] in TARGET_CASES:
            bench[r["case_id"]] = r

# Load baseline 100
base = {}
with open("data/evaluation/results/eval_dev_ollama_100case_full_20261110.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["case_id"] in TARGET_CASES:
            base[r["case_id"]] = r

# Load remediated 100
rem = {}
with open("data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_4_remediated.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["case_id"] in TARGET_CASES:
            rem[r["case_id"]] = r

for cid in TARGET_CASES:
    b_rec = bench[cid]
    base_rec = base[cid]
    rem_rec = rem[cid]

    print("=" * 80)
    print(f"CASE: {cid} | SCHEME: {b_rec['scheme']}")
    print(f"CLAIM: {b_rec['claim_text']}")
    print(f"REF DATE: {b_rec.get('reference_date')} | GOLD: {b_rec['expected_category']}")
    print(f"GOLD RATIONALE: {b_rec.get('annotation_rationale')}")
    print("-" * 80)
    print(f"BASELINE   PRED: {base_rec['predicted_category']} (Correct: {base_rec['predicted_category'] == b_rec['expected_category']})")
    print(f"REMEDIATED PRED: {rem_rec['predicted_category']} (Correct: {rem_rec['predicted_category'] == b_rec['expected_category']})")
    print(f"BASELINE   REASONS: {base_rec.get('decision_reasons')}")
    print(f"REMEDIATED REASONS: {rem_rec.get('decision_reasons')}")
    print(f"BASELINE   MODULE SIGS: {base_rec.get('module_signals')}")
    print(f"REMEDIATED MODULE SIGS: {rem_rec.get('module_signals')}")

    print("\nBASELINE SUBCLAIMS:")
    for sc in base_rec.get("extracted_claims", []):
        print(f"  - [{sc.get('predicted_category')}] {sc.get('claim_text')}")
        print(f"    reasons: {sc.get('decision_reasons')}")

    print("\nREMEDIATED SUBCLAIMS:")
    for sc in rem_rec.get("extracted_claims", []):
        print(f"  - [{sc.get('predicted_category')}] {sc.get('claim_text')}")
        print(f"    reasons: {sc.get('decision_reasons')}")

    print("\nRETRIEVED SOURCES:")
    print("  Baseline  sources:", base_rec.get("retrieved_source_ids"))
    print("  Remediated sources:", rem_rec.get("retrieved_source_ids"))
    print("\n")

