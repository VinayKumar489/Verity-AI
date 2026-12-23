import json

f_base = 'data/evaluation/results/eval_dev_ollama_20case_baseline_top5.jsonl'
f_opt = 'data/evaluation/results/eval_dev_ollama_20case_opt_top3.jsonl'

def audit_execution(path, name):
    recs = [json.loads(line) for line in open(path, 'r', encoding='utf-8') if line.strip()]
    cids = [r['case_id'] for r in recs]
    unique_cids = set(cids)
    splits = set(r.get('split') for r in recs)
    providers = set(r.get('configuration_fingerprint', {}).get('provider') for r in recs)
    models = set(r.get('configuration_fingerprint', {}).get('model') for r in recs)
    commits = set(r.get('git_commit') for r in recs)
    fp_hashes = set(r.get('configuration_fingerprint', {}).get('fingerprint_hash') for r in recs)
    top_ns = set(r.get('configuration_fingerprint', {}).get('top_n_evidence') for r in recs)
    compacts = set(r.get('configuration_fingerprint', {}).get('compact_schema') for r in recs)
    
    success_recs = [r for r in recs if r.get('execution_status') == 'SUCCESS']
    failed_recs = [r for r in recs if r.get('execution_status') != 'SUCCESS']
    
    # Check SUCCESS have valid predictions
    succ_preds_valid = all(r.get('predicted_category') is not None for r in success_recs)
    # Check Failed have null predictions
    fail_preds_null = all(r.get('predicted_category') is None for r in failed_recs)
    
    print(f"=== {name} ({path}) ===")
    print(f"  Total records: {len(recs)}")
    print(f"  Unique case IDs: {len(unique_cids)}")
    print(f"  Duplicates: {len(recs) - len(unique_cids)}")
    print(f"  Splits present: {splits} (Any TEST? {'TEST' in splits or 'test' in splits})")
    print(f"  Providers: {providers}")
    print(f"  Models: {models}")
    print(f"  Commits: {commits}")
    print(f"  Fingerprint hashes: {fp_hashes}")
    print(f"  top_n_evidence: {top_ns}")
    print(f"  compact_schema: {compacts}")
    print(f"  SUCCESS count: {len(success_recs)} (All have valid predicted_category: {succ_preds_valid})")
    print(f"  FAILED count: {len(failed_recs)} (All have predicted_category is None: {fail_preds_null})")
    for fr in failed_recs:
        print(f"    Failed case: {fr['case_id']} | status: {fr.get('execution_status')} | error_type: {fr.get('error_type')} | pred: {fr.get('predicted_category')}")
    return recs

r_base = audit_execution(f_base, "BASELINE TOP-5")
r_opt = audit_execution(f_opt, "OPTIMIZED TOP-3")

# Check identical case IDs
cids_base = [r['case_id'] for r in r_base]
cids_opt = [r['case_id'] for r in r_opt]
print("\nCase ID sets identical?", cids_base == cids_opt)

