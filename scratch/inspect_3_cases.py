import json

bm_path = 'data/evaluation/benchmark_dataset.jsonl'
f_base = 'data/evaluation/results/eval_dev_ollama_20case_baseline_top5.jsonl'
f_opt = 'data/evaluation/results/eval_dev_ollama_20case_opt_top3.jsonl'

target_cases = ['BENCH-PMA-001', 'BENCH-PMK-001', 'BENCH-JAY-003']

bm_recs = {}
with open(bm_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r['case_id'] in target_cases:
            bm_recs[r['case_id']] = r

base_recs = {}
with open(f_base, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r['case_id'] in target_cases:
            base_recs[r['case_id']] = r

opt_recs = {}
with open(f_opt, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r['case_id'] in target_cases:
            opt_recs[r['case_id']] = r

for cid in target_cases:
    print("="*70)
    print(f"CASE: {cid}")
    print("="*70)
    bm = bm_recs[cid]
    b = base_recs[cid]
    o = opt_recs[cid]
    
    print("1. CANONICAL BENCHMARK:")
    print("  Scheme:", bm.get('scheme'))
    print("  Claim Text:", bm.get('claim_text'))
    print("  Gold Label:", bm.get('expected_category'))
    print("  Difficulty:", bm.get('difficulty'))
    print("  Rationale:", bm.get('annotation_rationale'))
    print("  Gold Evidence Chunks:", bm.get('gold_evidence_chunks'))
    print("  Gold Source IDs:", bm.get('gold_source_ids'))
    
    print("\n2. BASELINE TOP-5 EXECUTION:")
    print("  Status:", b.get('execution_status'))
    print("  Predicted:", b.get('predicted_category'))
    print("  Error Type:", b.get('error_type'))
    print("  Error Message:", b.get('error_message'))
    print("  Processing Time (ms):", b.get('processing_time_ms'))
    
    print("\n3. OPTIMIZED TOP-3 EXECUTION:")
    print("  Status:", o.get('execution_status'))
    print("  Predicted:", o.get('predicted_category'))
    print("  Processing Time (ms):", o.get('processing_time_ms'))
    print("  Overall Decision Category:", o.get('overall_decision_category'))
    print("  Decision Strength:", o.get('decision_strength'))
    print("  Decision Reasons:", o.get('decision_reasons'))
    print("  Claim Mapping Status:", o.get('claim_mapping_status'))
    print("  Claim Mapping:", json.dumps(o.get('claim_mapping'), indent=2))
    print("  Extracted Claims:", json.dumps(o.get('extracted_claims'), indent=2))
    print("  Retrieved Evidence IDs:", o.get('retrieved_evidence_ids'))
    print("  Retrieved Source IDs:", o.get('retrieved_source_ids'))
    print("  Retrieval Scores:", o.get('retrieval_scores'))
    print("  Module Signals:", json.dumps(o.get('module_signals'), indent=2))

