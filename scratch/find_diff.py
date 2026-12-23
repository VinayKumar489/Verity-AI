import json

with open('data/evaluation/results/eval_dev_ollama_20case_baseline_top5.jsonl') as f:
    recs = [json.loads(l) for l in f]

lats = [r.get('processing_time_ms', 0)/1000.0 for r in recs]
print('All 20 sum:', sum(lats))
diff = 8405.05 - 7149.1
print('Diff is:', diff)
for i, l in enumerate(lats):
    cid = recs[i]['case_id']
    if abs(diff - l) < 50:
        print(f"Excluding case {cid} ({l}s) leaves {8405.05 - l}s (delta: {abs(diff-l)}s)")

# Check BENCH-PMA-001 (1210.19s)
# 8405.05 - 1210.19 = 7194.86s
# What about BENCH-CSS-001 (257.6s) + other?

