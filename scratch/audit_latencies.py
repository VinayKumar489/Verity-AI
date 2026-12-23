import json
import numpy as np

f_base = 'data/evaluation/results/eval_dev_ollama_20case_baseline_top5.jsonl'
f_opt = 'data/evaluation/results/eval_dev_ollama_20case_opt_top3.jsonl'

def audit_latencies(path, name):
    recs = [json.loads(line) for line in open(path, 'r', encoding='utf-8') if line.strip()]
    
    print(f"=== LATENCY AUDIT: {name} ===")
    lats_ms = []
    lats_s = []
    cases_detail = []
    
    for r in recs:
        cid = r['case_id']
        stat = r.get('execution_status')
        ms = r.get('processing_time_ms')
        s = ms / 1000.0 if ms is not None else None
        lats_ms.append(ms)
        lats_s.append(s)
        cases_detail.append((cid, stat, ms, s))
        print(f"  {cid:15} | status: {stat:7} | ms: {ms:10.2f} | s: {s:7.2f}s")
        
    valid_ms = [m for m in lats_ms if m is not None]
    valid_s = [s for s in lats_s if s is not None]
    
    sum_ms = sum(valid_ms)
    sum_s = sum(valid_s)
    mean_ms = sum_ms / len(valid_ms)
    mean_s = sum_s / len(valid_s)
    median_s = np.median(valid_s)
    p90_s = np.percentile(valid_s, 90)
    p95_s = np.percentile(valid_s, 95)
    
    print(f"\nSummary for {name}:")
    print(f"  Count of cases: {len(valid_s)}")
    print(f"  Exact sum of latency (ms): {sum_ms:.2f} ms")
    print(f"  Exact sum of latency (s):  {sum_s:.2f} s")
    print(f"  Arithmetic mean (s):       {mean_s:.2f} s ({mean_ms:.2f} ms)")
    print(f"  Expected sum from mean:    {mean_s * len(valid_s):.2f} s")
    print(f"  Median latency (s):        {median_s:.2f} s")
    print(f"  P90 latency (s):           {p90_s:.2f} s")
    print(f"  P95 latency (s):           {p95_s:.2f} s")
    
    # Check completed only vs all cases
    completed_s = [s for cid, stat, ms, s in cases_detail if stat == 'SUCCESS']
    failed_s = [s for cid, stat, ms, s in cases_detail if stat != 'SUCCESS']
    print(f"\n  Completed cases only (N={len(completed_s)}):")
    print(f"    Sum: {sum(completed_s):.2f}s, Mean: {np.mean(completed_s):.2f}s, Median: {np.median(completed_s):.2f}s")
    print(f"  Failed (Timeout) cases (N={len(failed_s)}):")
    if failed_s:
        print(f"    Sum: {sum(failed_s):.2f}s, Mean: {np.mean(failed_s):.2f}s, Median: {np.median(failed_s):.2f}s")
        
    return sum_s, mean_s

audit_latencies(f_base, "Baseline Top-5 Full")
audit_latencies(f_opt, "Optimized Top-3 Compact")

