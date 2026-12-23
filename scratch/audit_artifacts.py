import csv
import json

print("=== 1. CHECK TABLE 02 (Classification Metrics) ===")
with open('research/tables/table_02_classification_metrics.csv', 'r', encoding='utf-8') as f:
    rdr = csv.DictReader(f)
    for row in rdr:
        if '20-Case' in row['Run Name']:
            print(dict(row))

print("\n=== 2. CHECK TABLE 04 (Ablation Comparison) ===")
with open('research/tables/table_04_ablation_comparison.csv', 'r', encoding='utf-8') as f:
    rdr = csv.DictReader(f)
    rows = list(rdr)
    print(f"Total rows in table_04: {len(rows)}")
    agreements = [r['Agreement'] for r in rows]
    print(f"Agreement categories: {set(agreements)}")
    print(f"Counts: Identical={agreements.count('Identical')}, Resolved={agreements.count('Resolved')}, Mismatch={agreements.count('Mismatch')}")

print("\n=== 3. CHECK TABLE 05 (Operational Performance) ===")
with open('research/tables/table_05_operational_performance.csv', 'r', encoding='utf-8') as f:
    rdr = csv.DictReader(f)
    for row in rdr:
        if '20-Case' in row['Evaluation Run']:
            print(dict(row))

print("\n=== 4. CHECK RESEARCH EVALUATION SUMMARY (Markdown) ===")
with open('research/reports/research_evaluation_summary.md', 'r', encoding='utf-8') as f:
    text = f.read()
    print("Does Markdown contain 20-Case Baseline?", "Ollama 20-Case Baseline (Top-5)" in text)
    print("Does Markdown contain 20-Case Optimized?", "Ollama 20-Case Optimized (Top-3)" in text)
    # Check table rows in summary
    for line in text.splitlines():
        if '20-Case' in line:
            print("  MD Line:", line)

