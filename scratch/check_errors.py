import csv

with open('research/tables/table_06_error_analysis.csv', 'r', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

b_errs = [r for r in rows if r['Evaluation Run'] == 'Ollama 20-Case Baseline (Top-5)']
o_errs = [r for r in rows if r['Evaluation Run'] == 'Ollama 20-Case Optimized (Top-3)']

print(f"Baseline error records: {len(b_errs)}")
for r in b_errs:
    print(f"  {r['Case ID']} | {r['Scheme']} | {r['Error Taxonomy']} | Gold: {r['Expected Gold']} | Pred: {r['Predicted']}")

print(f"\nOptimized error records: {len(o_errs)}")
for r in o_errs:
    print(f"  {r['Case ID']} | {r['Scheme']} | {r['Error Taxonomy']} | Gold: {r['Expected Gold']} | Pred: {r['Predicted']}")

