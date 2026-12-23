import json

f_base = 'data/evaluation/results/eval_dev_ollama_20case_baseline_top5.jsonl'
f_opt = 'data/evaluation/results/eval_dev_ollama_20case_opt_top3.jsonl'

b_recs = {r['case_id']: r for r in [json.loads(l) for l in open(f_base, 'r', encoding='utf-8') if l.strip()]}
o_recs = {r['case_id']: r for r in [json.loads(l) for l in open(f_opt, 'r', encoding='utf-8') if l.strip()]}

common_cids = [cid for cid, r in b_recs.items() if r.get('execution_status') == 'SUCCESS' and o_recs[cid].get('execution_status') == 'SUCCESS']
recovered_cids = [cid for cid, r in b_recs.items() if r.get('execution_status') != 'SUCCESS' and o_recs[cid].get('execution_status') == 'SUCCESS']

print(f"Common completed cases: {len(common_cids)} / 20")
print(f"Recovered baseline timeout cases: {len(recovered_cids)} / 20")

# 1. Common completed cases
base_corr = 0
opt_corr = 0
agreements = 0
disagreements = []

print("\n=== COMMON COMPLETED CASES (N=12) ===")
for cid in sorted(common_cids):
    b = b_recs[cid]
    o = o_recs[cid]
    gold = b['expected_category']
    bp = b['predicted_category']
    op = o['predicted_category']
    scheme = b['scheme']
    b_ok = (bp == gold)
    o_ok = (op == gold)
    if b_ok: base_corr += 1
    if o_ok: opt_corr += 1
    if bp == op:
        agreements += 1
    else:
        disagreements.append((cid, scheme, gold, bp, op))
    print(f"{cid} | {scheme} | Gold: {gold} | Base: {bp} (match={b_ok}) | Opt: {op} (match={o_ok}) | Identical: {bp == op}")

print(f"\nSummary of Common Subset (N={len(common_cids)}):")
print(f"  Prediction Agreement: {agreements} / {len(common_cids)} ({agreements/len(common_cids)*100:.1f}%)")
print(f"  Baseline Correct:     {base_corr} / {len(common_cids)} ({base_corr/len(common_cids)*100:.1f}%)")
print(f"  Optimized Correct:    {opt_corr} / {len(common_cids)} ({opt_corr/len(common_cids)*100:.1f}%)")
print(f"  Disagreements count:  {len(disagreements)}")
for cid, s, g, bp, op in disagreements:
    print(f"    {cid} ({s}): Gold={g} | Base={bp} | Opt={op}")

print("\n=== RECOVERED BASELINE TIMEOUT CASES (N=8) ===")
rec_corr = 0
for cid in sorted(recovered_cids):
    b = b_recs[cid]
    o = o_recs[cid]
    gold = b['expected_category']
    op = o['predicted_category']
    scheme = b['scheme']
    o_ok = (op == gold)
    if o_ok: rec_corr += 1
    b_lat = b.get('processing_time_ms', 0) / 1000.0
    o_lat = o.get('processing_time_ms', 0) / 1000.0
    print(f"{cid} | {scheme} | Gold: {gold} | Base: TIMEOUT ({b_lat:.1f}s) | Opt: {op} ({o_lat:.1f}s, match={o_ok})")

print(f"\nRecovered cases correct: {rec_corr} / {len(recovered_cids)} ({rec_corr/len(recovered_cids)*100:.1f}%)")

