import json
import hashlib
from collections import defaultdict

bm_path = 'data/evaluation/benchmark_dataset.jsonl'
f_base = 'data/evaluation/results/eval_dev_ollama_20case_baseline_top5.jsonl'
f_opt = 'data/evaluation/results/eval_dev_ollama_20case_opt_top3.jsonl'

# 1. Benchmark Audit
target_ids = [
    'BENCH-PMK-001', 'BENCH-PMK-002', 'BENCH-PMK-003', 'BENCH-PMK-004',
    'BENCH-JAY-001', 'BENCH-JAY-002', 'BENCH-JAY-003', 'BENCH-JAY-004',
    'BENCH-PMA-001', 'BENCH-PMA-002', 'BENCH-PMA-003', 'BENCH-PMA-004',
    'BENCH-PMU-001', 'BENCH-PMU-002', 'BENCH-PMU-003', 'BENCH-PMU-004',
    'BENCH-CSS-001', 'BENCH-CSS-002', 'BENCH-CSS-003', 'BENCH-CSS-004'
]

bm_recs = {}
with open(bm_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r['case_id'] in target_ids:
            bm_recs[r['case_id']] = r

print("=== 1. CANONICAL BENCHMARK RECORDS (PMAY-U) ===")
for cid in ['BENCH-PMA-001', 'BENCH-PMA-002', 'BENCH-PMA-003', 'BENCH-PMA-004']:
    r = bm_recs[cid]
    print(f"Case ID: {cid}")
    print(f"  Split: {r.get('split')}")
    print(f"  Scheme: {r.get('scheme')}")
    print(f"  Expected: {r.get('expected_category')}")
    print(f"  Claim Text: {repr(r.get('claim_text'))}")
    print(f"  Difficulty: {r.get('difficulty')}")
    print(f"  Rationale: {r.get('annotation_rationale', '')[:100]}...")

print("\n=== 2. ALL 20 BENCHMARK CASES DETAILS ===")
for cid in target_ids:
    r = bm_recs[cid]
    print(f"{cid} | {r.get('scheme')} | {r.get('split')} | {r.get('expected_category')} | {r.get('claim_text')[:80]}...")

