import json
from collections import defaultdict

def scheme_breakdown(path):
    recs = [json.loads(l) for l in open(path, 'r', encoding='utf-8') if l.strip()]
    by_s = defaultdict(list)
    for r in recs:
        by_s[r['scheme']].append(r)
    
    out = {}
    for s, slist in sorted(by_s.items()):
        total = len(slist)
        succ = sum(1 for r in slist if r.get('execution_status') == 'SUCCESS')
        correct = sum(1 for r in slist if r.get('execution_status') == 'SUCCESS' and r.get('predicted_category') == r.get('expected_category'))
        acc_comp = (correct / succ) if succ > 0 else 0.0
        acc_sel = (correct / total) if total > 0 else 0.0
        lats = [r.get('processing_time_ms', 0) for r in slist if r.get('processing_time_ms')]
        mean_lat = (sum(lats) / len(lats) / 1000.0) if lats else 0.0
        out[s] = {'total': total, 'success': succ, 'correct': correct, 'acc_completed': acc_comp, 'acc_selected': acc_sel, 'mean_lat_s': mean_lat}
    return out

base_s = scheme_breakdown('data/evaluation/results/eval_dev_ollama_20case_baseline_top5.jsonl')
opt_s = scheme_breakdown('data/evaluation/results/eval_dev_ollama_20case_opt_top3.jsonl')

print('=== PER-SCHEME BREAKDOWN ===')
for s in sorted(base_s.keys()):
    b = base_s[s]
    o = opt_s[s]
    print(f'{s}:')
    print(f'  Baseline Top-5: Completed {b["success"]}/{b["total"]} ({b["success"]/b["total"]*100:.0f}%), Correct {b["correct"]}/{b["success"]} (Acc: {b["acc_completed"]*100:.1f}%), Mean Lat: {b["mean_lat_s"]:.1f}s')
    print(f'  Optimized Top-3: Completed {o["success"]}/{o["total"]} ({o["success"]/o["total"]*100:.0f}%), Correct {o["correct"]}/{o["success"]} (Acc: {o["acc_completed"]*100:.1f}%), Mean Lat: {o["mean_lat_s"]:.1f}s')

