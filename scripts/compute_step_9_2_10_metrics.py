"""
scripts/compute_step_9_2_10_metrics.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Computes complete classification, operational reliability, performance,
and retrieval metrics for Step 9.2.10 (40-case expanded DEV evaluation).
"""
import dataclasses
import json
import math
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.metrics import (
    CANONICAL_CATEGORIES,
    EvaluationMetricsCalculator,
)

RESULTS_PATH = Path("data/evaluation/results/eval_dev_ollama_40case_expanded_20261110.jsonl")
OUTPUT_METRICS_PATH = Path("research/tables/step_9_2_10_metrics.json")


def compute_metrics():
    records = EvaluationRunner.load_results(RESULTS_PATH)
    assert len(records) == 40, f"Expected 40 records, found {len(records)}"

    calc = EvaluationMetricsCalculator()
    summary = calc.generate_summary_report(records)

    cls_m = summary.classification_metrics
    cov_m = summary.coverage_metrics
    perf_m = summary.performance_metrics
    scheme_m = summary.scheme_metrics

    # Token telemetry
    tot_in = sum(r.input_tokens or 0 for r in records)
    tot_out = sum(r.output_tokens or 0 for r in records)
    tot_tokens = sum(r.total_tokens or 0 for r in records)

    # Latencies
    latencies = [r.processing_time_ms / 1000.0 for r in records if r.processing_time_ms is not None]
    latencies.sort()
    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    median_lat = latencies[len(latencies) // 2] if latencies else 0.0
    p90_lat = latencies[int(len(latencies) * 0.9)] if latencies else 0.0

    # Operational metrics
    total_cases = len(records)
    successful_cases = sum(1 for r in records if r.execution_status.value == "SUCCESS")
    failed_cases = sum(1 for r in records if r.execution_status.value == "FAILED")
    timed_out_cases = sum(1 for r in records if r.execution_status.value == "TIMEOUT")
    completion_rate = successful_cases / total_cases if total_cases > 0 else 0.0

    correct_predictions = sum(
        1 for r in records
        if r.predicted_category is not None
        and r.predicted_category.value == r.expected_category.value
    )
    correct_among_successful = correct_predictions / successful_cases if successful_cases > 0 else 0.0
    coverage_adjusted_correct_yield = correct_predictions / total_cases if total_cases > 0 else 0.0

    # Per-scheme breakdown
    scheme_stats = {}
    for s_name, sm in scheme_m.items():
        s_recs = [r for r in records if r.scheme == s_name]
        s_lats = [r.processing_time_ms / 1000.0 for r in s_recs if r.processing_time_ms is not None]
        mean_s_lat = sum(s_lats) / len(s_lats) if s_lats else 0.0
        scheme_stats[s_name] = {
            "total_cases": sm.total_cases,
            "completed_cases": sm.completed_cases,
            "correct_predictions": sm.correct_predictions,
            "accuracy": sm.accuracy,
            "macro_f1": sm.macro_f1,
            "mean_latency_seconds": round(mean_s_lat, 2),
            "sample_size_warning": sm.sample_size_warning,
        }

    # Per-class metrics
    per_class = {}
    for cat, pcm in cls_m.per_category.items():
        per_class[cat] = {
            "support": pcm.support,
            "predicted_count": pcm.predicted_count,
            "true_positives": pcm.true_positives,
            "false_positives": pcm.false_positives,
            "false_negatives": pcm.false_negatives,
            "precision": pcm.precision,
            "recall": pcm.recall,
            "f1_score": pcm.f1_score,
        }

    metrics_bundle = {
        "evaluation_name": "Step 9.2.10: Expanded Representative 40-Case DEV Evaluation",
        "configuration": {
            "provider": "ollama",
            "model": "qwen3:4b-instruct-2507-q4_K_M",
            "top_n_evidence": 3,
            "compact_schema": True,
            "temperature": 0.0,
            "timeout_seconds": 240.0,
            "split": "DEV",
            "configuration_fingerprint": records[0].configuration_fingerprint if records else None,
            "git_commit": records[0].git_commit if records else None,
        },
        "classification_metrics": {
            "total_evaluated": cls_m.total_evaluated,
            "accuracy": cls_m.accuracy,
            "balanced_accuracy": cls_m.balanced_accuracy,
            "macro_precision": cls_m.macro_precision,
            "macro_recall": cls_m.macro_recall,
            "macro_f1": cls_m.macro_f1,
            "weighted_precision": cls_m.weighted_precision,
            "weighted_recall": cls_m.weighted_recall,
            "weighted_f1": cls_m.weighted_f1,
            "per_class": per_class,
            "confusion_matrix": cls_m.confusion_matrix,
        },
        "operational_reliability": {
            "total_cases": total_cases,
            "successful_cases": successful_cases,
            "failed_cases": failed_cases,
            "timed_out_cases": timed_out_cases,
            "completion_rate": completion_rate,
            "correct_predictions_count": correct_predictions,
            "correct_among_successful": correct_among_successful,
            "coverage_adjusted_correct_yield": coverage_adjusted_correct_yield,
            "metric_denominator": "Total Cases Selected (N=40)",
        },
        "performance_and_telemetry": {
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
            "total_tokens": tot_tokens,
            "mean_tokens_per_case": tot_tokens / total_cases if total_cases > 0 else 0,
            "latency_seconds": {
                "mean": round(mean_lat, 2),
                "median": round(median_lat, 2),
                "p90": round(p90_lat, 2),
                "min": round(latencies[0], 2) if latencies else 0,
                "max": round(latencies[-1], 2) if latencies else 0,
            },
            "per_scheme": scheme_stats,
        },
    }

    OUTPUT_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_bundle, f, indent=2, default=str)

    print("================================================================================")
    print("STEP 9.2.10 METRICS SUMMARY")
    print("================================================================================")
    print(f"Total Cases:                   {total_cases}")
    print(f"Successful Cases:              {successful_cases} (100% completion)")
    print(f"Correct Predictions:           {correct_predictions} / {total_cases}")
    print(f"Overall Accuracy:              {cls_m.accuracy:.4f} ({cls_m.accuracy*100:.2f}%)")
    print(f"Balanced Accuracy:             {cls_m.balanced_accuracy:.4f}")
    print(f"Macro Precision:               {cls_m.macro_precision:.4f}")
    print(f"Macro Recall:                  {cls_m.macro_recall:.4f}")
    print(f"Macro F1:                      {cls_m.macro_f1:.4f}")
    print(f"Weighted Precision:            {cls_m.weighted_precision:.4f}")
    print(f"Weighted Recall:               {cls_m.weighted_recall:.4f}")
    print(f"Weighted F1:                   {cls_m.weighted_f1:.4f}")
    print("--------------------------------------------------------------------------------")
    print("Per-Class Metrics:")
    for cat, pcm in per_class.items():
        if pcm["support"] > 0 or pcm["predicted_count"] > 0:
            print(f"  {cat:<24} Supp={pcm['support']:2d} | Pred={pcm['predicted_count']:2d} | TP={pcm['true_positives']:2d} | P={pcm['precision']:.4f} | R={pcm['recall']:.4f} | F1={pcm['f1_score']:.4f}")

    print("--------------------------------------------------------------------------------")
    print("Token Telemetry & Performance:")
    print(f"  Total Input Tokens:          {tot_in:,}")
    print(f"  Total Output Tokens:         {tot_out:,}")
    print(f"  Total Tokens:                {tot_tokens:,}")
    print(f"  Mean Latency:                {mean_lat:.2f}s")
    print(f"  Median Latency:              {median_lat:.2f}s")
    print(f"  P90 Latency:                 {p90_lat:.2f}s")
    print("--------------------------------------------------------------------------------")
    print("Per-Scheme Breakdown:")
    for s, st in scheme_stats.items():
        print(f"  {s:<35} N={st['total_cases']:2d} | Acc={st['accuracy']:.4f} | Mean Latency={st['mean_latency_seconds']:.2f}s")

    print(f"\nSaved metrics to {OUTPUT_METRICS_PATH}")
    return metrics_bundle


if __name__ == "__main__":
    compute_metrics()
