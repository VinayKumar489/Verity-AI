"""
Analyze Step 9.4 full DEV benchmark execution results.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.evaluation.eval_runner_schema import EvaluationResultRecord
from verity.evaluation.metrics import EvaluationMetricsCalculator

RESULTS_PATH = Path("data/evaluation/results/eval_dev_full_20261108_141100.jsonl")

def main():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        records = [EvaluationResultRecord.model_validate_json(line) for line in f if line.strip()]

    print(f"Total records in benchmark run: {len(records)}")

    # 1. Execution status counts
    status_counts = Counter(r.execution_status.value for r in records)
    print("\n=== EXECUTION RELIABILITY ===")
    for status, count in status_counts.items():
        print(f"  {status:25s}: {count} ({count/len(records):.1%})")

    # Error type breakdown
    error_counts = Counter(r.error_type for r in records if r.error_type)
    print("\n=== FAILURE BREAKDOWN BY ERROR TYPE ===")
    for err, count in error_counts.items():
        print(f"  {err:30s}: {count}")

    # Completed vs failed
    completed = [r for r in records if r.execution_status.value == "SUCCESS"]
    failed = [r for r in records if r.execution_status.value != "SUCCESS"]

    print(f"\nCompleted cases: {len(completed)}")
    print(f"Failed cases:    {len(failed)}")

    # Inspect the MATCHER_FAILED cases
    print("\n=== MATCHER_FAILED CASES ===")
    for r in records:
        if r.execution_status.value == "MATCHER_FAILED":
            print(f"Case: {r.case_id} ({r.scheme})")
            print(f"  Input: {r.input_claim[:100]}...")
            print(f"  Error: {r.error_message}")

    # Scheme-wise execution breakdown
    print("\n=== SCHEME-WISE EXECUTION BREAKDOWN ===")
    schemes = sorted(list(set(r.scheme for r in records)))
    for sc in schemes:
        sc_recs = [r for r in records if r.scheme == sc]
        sc_comp = [r for r in sc_recs if r.execution_status.value == "SUCCESS"]
        sc_fail = [r for r in sc_recs if r.execution_status.value != "SUCCESS"]
        print(f"  {sc:35s}: Total={len(sc_recs)}, Completed={len(sc_comp)}, Failed={len(sc_fail)} (Coverage: {len(sc_comp)/len(sc_recs):.1%})")

    # 2. Performance & Latency analysis
    print("\n=== PERFORMANCE & LATENCY ANALYSIS ===")
    latencies = [r.processing_time_ms for r in records if r.processing_time_ms is not None]
    completed_latencies = [r.processing_time_ms for r in completed if r.processing_time_ms is not None]

    if latencies:
        print(f"All Cases (N={len(latencies)}):")
        print(f"  Mean Latency:   {np.mean(latencies):.1f} ms ({np.mean(latencies)/1000:.2f} s)")
        print(f"  Median (P50):   {np.median(latencies):.1f} ms ({np.median(latencies)/1000:.2f} s)")
        print(f"  P90 Latency:    {np.percentile(latencies, 90):.1f} ms ({np.percentile(latencies, 90)/1000:.2f} s)")
        print(f"  P95 Latency:    {np.percentile(latencies, 95):.1f} ms ({np.percentile(latencies, 95)/1000:.2f} s)")
        print(f"  Min Latency:    {np.min(latencies):.1f} ms")
        print(f"  Max Latency:    {np.max(latencies):.1f} ms ({np.max(latencies)/1000:.2f} s)")

    if completed_latencies:
        print(f"\nCompleted Cases Only (N={len(completed_latencies)}):")
        print(f"  Mean Latency:   {np.mean(completed_latencies):.1f} ms ({np.mean(completed_latencies)/1000:.2f} s)")
        print(f"  Median (P50):   {np.median(completed_latencies):.1f} ms ({np.median(completed_latencies)/1000:.2f} s)")
        print(f"  P90 Latency:    {np.percentile(completed_latencies, 90):.1f} ms ({np.percentile(completed_latencies, 90)/1000:.2f} s)")
        print(f"  P95 Latency:    {np.percentile(completed_latencies, 95):.1f} ms ({np.percentile(completed_latencies, 95)/1000:.2f} s)")
        print(f"  Min Latency:    {np.min(completed_latencies):.1f} ms")
        print(f"  Max Latency:    {np.max(completed_latencies):.1f} ms ({np.max(completed_latencies)/1000:.2f} s)")

    # 3. Classification metrics on completed cases
    print("\n=== CLASSIFICATION METRICS (COMPLETED CASES N=29) ===")
    calc = EvaluationMetricsCalculator()
    summary = calc.generate_summary_report(completed, run_id="eval-dev-full-step94", split="DEV")
    cm = summary.classification_metrics
    ab = summary.abstention_metrics

    print(f"Accuracy:                     {cm.accuracy:.4f} (on {cm.total_evaluated} evaluated)")
    print(f"Balanced Accuracy:            {cm.balanced_accuracy:.4f} ({cm.balanced_accuracy_definition})")
    print(f"Macro Precision:              {cm.macro_precision:.4f}")
    print(f"Macro Recall:                 {cm.macro_recall:.4f}")
    print(f"Macro F1:                     {cm.macro_f1:.4f}")
    print(f"Weighted Precision:           {cm.weighted_precision:.4f}")
    print(f"Weighted Recall:              {cm.weighted_recall:.4f}")
    print(f"Weighted F1:                  {cm.weighted_f1:.4f}")
    print(f"Selective Prediction Coverage:{ab.selective_prediction_coverage:.4f} ({ab.substantive_count}/{ab.total_predictions})")
    print(f"Selective Prediction Accuracy:{ab.selective_prediction_accuracy}")
    print(f"Decisive Accuracy:            {ab.accuracy_on_decisive}")
    print(f"Abstention Count:             {ab.abstention_count} (Rate: {ab.abstention_rate:.1%})")

    print("\nPer-Category Metrics:")
    for cat_name, pcm in cm.per_category.items():
        p_str = f"{pcm.precision:.4f}" if pcm.precision is not None else "None"
        r_str = f"{pcm.recall:.4f}" if pcm.recall is not None else "None"
        f1_str = f"{pcm.f1_score:.4f}" if pcm.f1_score is not None else "None"
        print(f"  {cat_name:25s}: P={p_str:7s}, R={r_str:7s}, F1={f1_str:7s}, Support={pcm.support}")

    print("\nConfusion Matrix (Rows=Gold, Cols=Pred):")
    cats = cm.categories
    print(f"Categories: {[c[:4] for c in cats]}")
    for row_idx, row in enumerate(cm.confusion_matrix):
        print(f"  {cats[row_idx]:25s}: {row}")

    # 4. Scheme-wise performance on completed cases
    print("\n=== SCHEME-WISE METRICS (COMPLETED CASES) ===")
    for sc, sm in summary.scheme_metrics.items():
        print(f"\nScheme: {sc} (N={sm.total_cases})")
        print(f"  Completed: {sm.completed_cases} / {sm.total_cases} (Coverage: {sm.prediction_coverage:.1%})")
        print(f"  Accuracy: {sm.accuracy}")
        print(f"  Macro F1: {sm.macro_f1}")
        print(f"  Gold Distribution: {sm.expected_distribution}")
        print(f"  Predicted Distribution: {sm.predicted_distribution}")
        if sm.sample_size_warning:
            print(f"  Warning:  {sm.sample_size_warning}")

    # 5. Disagreements audit
    print("\n=== DISAGREEMENTS AUDIT (COMPLETED CASES) ===")
    disagreements = [r for r in completed if r.predicted_category != r.expected_category]
    agreements = [r for r in completed if r.predicted_category == r.expected_category]
    print(f"Agreements:   {len(agreements)} / {len(completed)} ({len(agreements)/len(completed):.1%})")
    print(f"Disagreements:{len(disagreements)} / {len(completed)} ({len(disagreements)/len(completed):.1%})")

    for d in disagreements:
        print(f"\n  Case ID: {d.case_id} ({d.scheme})")
        print(f"    Claim:     {d.input_claim[:90]}...")
        print(f"    Gold:      {d.expected_category} | Predicted: {d.predicted_category} (strength={d.decision_strength})")
        print(f"    Mapping:   {d.claim_mapping_status} | Extracted Claims: {len(d.extracted_claims)}")
        print(f"    Reasons:   {d.decision_reasons}")

if __name__ == "__main__":
    main()
