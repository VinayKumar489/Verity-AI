import json
from pathlib import Path

target_ids = [
    'BENCH-JAY-003',
    'BENCH-PMA-001',
    'BENCH-PMK-001',
    'BENCH-PMA-002',
    'BENCH-PMA-004',
    'BENCH-PMK-002',
    'BENCH-PMU-002'
]

path = Path('data/evaluation/results/eval_dev_ollama_100case_full_20261110.jsonl')
with open(path, 'r', encoding='utf-8') as f:
    records = {r['case_id']: r for r in (json.loads(line) for line in f if line.strip()) if r['case_id'] in target_ids}

for cid in target_ids:
    r = records.get(cid)
    if not r:
        print(f"Case {cid} not found!")
        continue
    print("=" * 80)
    print("Case ID:   ", cid)
    print("Scheme:    ", r.get("scheme"))
    print("Claim:     ", r.get("input_claim"))
    print("Expected:  ", r.get("expected_category"))
    print("Predicted: ", r.get("predicted_category"))
    print("Match:     ", r.get("expected_category") == r.get("predicted_category"))
    print("Status:    ", r.get("execution_status"))
    proc_time = (r.get("processing_time_ms") or 0) / 1000.0
    print(f"Time (s):   {proc_time:.2f}")
    print(f"Tokens:     In={r.get('input_tokens')} Out={r.get('output_tokens')} Total={r.get('total_tokens')}")
    print("Extracted Claims:")
    for ec in r.get("extracted_claims", []):
        print(f"  - Claim ID: {ec.get('claim_id')}")
        print(f"    Text:     {ec.get('claim_text')}")
        print(f"    Pred:     {ec.get('predicted_category')}")
        print(f"    Strength: {ec.get('decision_strength')}")
        print(f"    Reasons:  {ec.get('decision_reasons')}")
    print("Retrieved Evidence IDs:", r.get("retrieved_evidence_ids"))
    print("Retrieved Source IDs:  ", r.get("retrieved_source_ids"))
    print("Module Signals:        ", r.get("module_signals"))

