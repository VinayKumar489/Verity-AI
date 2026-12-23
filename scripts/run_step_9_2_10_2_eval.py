"""
scripts/run_step_9_2_10_2_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.10.2: Full 100-Case DEV Evaluation.
Evaluates the complete canonical 100-case DEV benchmark using Ollama
(qwen3:4b-instruct-2507-q4_K_M) with Top-3 Compact Schema, Reference-Date-Aware
retrieval, Scheme Isolation, and Native Token Telemetry.

Resumes deterministically from the 40 validated records from Step 9.2.10
(which share the exact configuration fingerprint `ecc66bcea2705ef7`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Force Ollama provider configuration
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["OLLAMA_TIMEOUT"] = "240.0"

from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner, load_benchmark_jsonl
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.evaluation.metrics import EvaluationMetricsCalculator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("full_100case_dev_eval")


def get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    step_40_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_40case_expanded_20261110.jsonl"
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_full_20261110.jsonl"
    metrics_json_path = PROJECT_ROOT / "research" / "tables" / "step_9_2_10_2_metrics.json"

    historical_files = [
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_baseline_top5.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_opt_top3.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_targeted_postremediation_20261110.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_temporal_retrieval_postremediation_20261110.jsonl",
        step_40_path,
    ]

    print("=" * 80)
    print("STEP 9.2.10.2: FULL 100-CASE DEV BENCHMARK EVALUATION")
    print("=" * 80)

    # ── Phase 1: Preflight Verification ──────────────────────────────────────
    print("\n--- PHASE 1: PREFLIGHT VERIFICATION ---")
    git_commit = get_git_commit()
    print(f"Current Git Commit:         {git_commit}")

    # Benchmark Checksum
    bench_data = dataset_path.read_bytes()
    bench_sha = hashlib.sha256(bench_data).hexdigest()
    bench_checksum = bench_sha[:16]
    print(f"Benchmark Dataset Path:     {dataset_path}")
    print(f"Benchmark Dataset Checksum: {bench_checksum} (SHA-256: {bench_sha})")
    assert bench_checksum == "2721e4c1d37ed9de", f"Benchmark checksum mismatch: {bench_checksum}"

    # Verify DEV partition count
    all_records = load_benchmark_jsonl(dataset_path)
    dev_records = [r for r in all_records if r.split == SplitType.DEV]
    print(f"Total Canonical DEV Cases:  {len(dev_records)}")
    assert len(dev_records) == 100, f"Expected 100 DEV cases, got {len(dev_records)}"

    # Invariance: Ensure zero TEST split access
    for r in dev_records:
        assert r.split == SplitType.DEV, f"Case {r.case_id} is not DEV!"

    # Invariance: Output path must not collide with historical results
    for hf in historical_files:
        assert output_path != hf, f"Output path collides with historical file: {hf}"

    # Resume Initialization:
    # If output_path does not exist, pre-populate it with the 40 validated records
    # from step_40_path (identical fingerprint ecc66bcea2705ef7).
    if not output_path.exists():
        if step_40_path.exists():
            print(f"Pre-populating {output_path.name} from {step_40_path.name} (40 cases) to avoid redundant computation...")
            shutil.copyfile(step_40_path, output_path)
            print(f"Pre-populated {output_path.name} successfully.")
        else:
            print(f"Starting fresh evaluation in {output_path.name}.")
    else:
        print(f"Existing output file found at {output_path.name}; resuming execution.")

    # Verify Ollama service
    import httpx
    try:
        tag_resp = httpx.get("http://127.0.0.1:11434/api/tags", timeout=5.0)
        assert tag_resp.status_code == 200, f"Ollama HTTP {tag_resp.status_code}"
        models = [m["name"] for m in tag_resp.json().get("models", [])]
        assert any("qwen3:4b-instruct-2507-q4_K_M" in m for m in models), "Required model not in Ollama"
        print("Ollama Service:             ONLINE (Model: qwen3:4b-instruct-2507-q4_K_M verified)")
    except Exception as exc:
        print(f"Preflight FAILED: Ollama check error: {exc}")
        return 1

    # Configure Evaluation
    config = EvaluationRunConfig(
        dataset_path=dataset_path,
        output_path=output_path,
        split=SplitType.DEV,
        limit=100,
        batch_size=10,
        top_n_evidence=3,
        compact_schema=True,
        provider="ollama",
        model="qwen3:4b-instruct-2507-q4_K_M",
        temperature=0.0,
        timeout=240.0,
        max_retries=0,
        resume=True,
    )

    runner = EvaluationRunner(config=config)
    fp = runner.get_configuration_fingerprint()
    print(f"Configuration Fingerprint:  {fp.get('fingerprint_hash')} (Prompt FP: {fp.get('prompt_fingerprint')})")
    assert fp.get("fingerprint_hash") == "ecc66bcea2705ef7", f"Fingerprint mismatch: {fp.get('fingerprint_hash')}"

    # ── Phase 2: Execution ───────────────────────────────────────────────────
    print("\n--- PHASE 2: EXECUTING FULL 100-CASE DEV EVALUATION ---")
    start_eval_time = time.perf_counter()

    # Track memory
    try:
        import psutil
        process = psutil.Process()
        ram_start_mb = process.memory_info().rss / (1024 * 1024)
    except Exception:
        process = None
        ram_start_mb = 0.0

    manifest = runner.run_evaluation()
    elapsed = time.perf_counter() - start_eval_time

    peak_ram_mb = 0.0
    if process:
        try:
            peak_ram_mb = process.memory_info().rss / (1024 * 1024)
        except Exception:
            pass

    print(f"\nEvaluation completed in {elapsed:.2f}s ({elapsed/60:.2f} min)")
    print(f"Total Cases Executed in Run: {manifest.total_cases_executed}")
    print(f"Successful Cases in Run:     {manifest.successful_cases}")
    print(f"Failed Cases in Run:         {manifest.failed_cases}")
    print(f"Skipped Cases in Run:        {manifest.skipped_cases}")
    print(f"Peak RAM (Process RSS):      {peak_ram_mb:.1f} MB (Start: {ram_start_mb:.1f} MB)")
    assert output_path.exists(), f"Output file was not created: {output_path}"

    # ── Phase 3: Metrics Calculation & Verification ──────────────────────────
    print("\n--- PHASE 3: COMPUTING COMPREHENSIVE 100-CASE METRICS ---")
    records = runner.load_results(output_path)
    print(f"Total records in {output_path.name}: {len(records)}")
    assert len(records) == 100, f"Expected 100 records, got {len(records)}"

    calc = EvaluationMetricsCalculator()
    summary_report = calc.generate_summary_report(records)

    cls_m = summary_report.classification_metrics
    cov_m = summary_report.coverage_metrics
    perf_m = summary_report.performance_metrics

    print("\n" + "=" * 80)
    print("CLASSIFICATION METRICS (100 CANONICAL DEV CASES):")
    print("=" * 80)
    print(f"Accuracy:                  {cls_m.accuracy:.4f} ({cls_m.accuracy*100:.2f}%)")
    print(f"Balanced Accuracy:         {cls_m.balanced_accuracy:.4f}")
    print(f"Macro Precision (all 6):   {cls_m.macro_precision:.4f}")
    print(f"Macro Recall (all 6):      {cls_m.macro_recall:.4f}")
    print(f"Macro F1 (all 6):          {cls_m.macro_f1:.4f}")
    print(f"Weighted Precision:        {cls_m.weighted_precision:.4f}")
    print(f"Weighted Recall:           {cls_m.weighted_recall:.4f}")
    print(f"Weighted F1:               {cls_m.weighted_f1:.4f}")

    # Active gold categories macro metrics
    active_gold_cats = [cat for cat, m in cls_m.per_category.items() if m.support > 0]
    active_f1s = [cls_m.per_category[cat].f1_score for cat in active_gold_cats]
    active_precs = [cls_m.per_category[cat].precision for cat in active_gold_cats]
    active_recs = [cls_m.per_category[cat].recall for cat in active_gold_cats]
    macro_f1_active = sum(active_f1s) / len(active_f1s) if active_f1s else 0.0
    macro_prec_active = sum(active_precs) / len(active_precs) if active_precs else 0.0
    macro_rec_active = sum(active_recs) / len(active_recs) if active_recs else 0.0
    print(f"Macro Precision (active 4):{macro_prec_active:.4f}")
    print(f"Macro Recall (active 4):   {macro_rec_active:.4f}")
    print(f"Macro F1 (active 4 gold):  {macro_f1_active:.4f}")

    print("\nPer-Class Breakdown:")
    for cat, pcm in cls_m.per_category.items():
        print(f"  {cat:<24} Support={pcm.support:2d} | Pred={pcm.predicted_count:2d} | TP={pcm.true_positives:2d} | P={pcm.precision:.4f} | R={pcm.recall:.4f} | F1={pcm.f1_score:.4f}")

    print("\nFull 6x6 Confusion Matrix (Rows: Expected, Columns: Predicted):")
    cols = ["SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE", "CONFLICTING_EVIDENCE", "TEMPORALLY_UNDETERMINED"]
    # Reconstruct matrix
    row_header = "Expected \\ Pred".ljust(24) + "".join(f"{c[:8]:>10}" for c in cols)
    print(row_header)
    for exp_cat in cols:
        counts = []
        for pred_cat in cols:
            cnt = sum(1 for r in records if (r.expected_category.value if hasattr(r.expected_category, 'value') else str(r.expected_category)) == exp_cat
                      and (r.predicted_category.value if hasattr(r.predicted_category, 'value') else str(r.predicted_category)) == pred_cat)
            counts.append(cnt)
        print(f"{exp_cat:<24}" + "".join(f"{cnt:>10}" for cnt in counts))

    print("\n" + "=" * 80)
    print("OPERATIONAL RELIABILITY & COVERAGE METRICS:")
    print("=" * 80)
    print(f"Total Cases:                   {cov_m.total_executed_cases}")
    print(f"Successful Cases:              {cov_m.successful_completions}")
    print(f"Failed Cases:                  {cov_m.failed_cases}")
    print(f"Timed-out Cases:               {cov_m.failure_breakdown.get('TIMEOUT', 0)}")
    print(f"Completion Rate:               {cov_m.execution_completion_rate:.4f} ({cov_m.execution_completion_rate*100:.2f}%)")
    cov_adj_yield = cls_m.accuracy * cov_m.prediction_coverage
    print(f"Correct Yield (Coverage-Adj):  {cov_adj_yield:.4f} ({cov_adj_yield*100:.2f}%)")

    # Tokens & Latency
    tot_in = sum(r.input_tokens or 0 for r in records)
    tot_out = sum(r.output_tokens or 0 for r in records)
    tot_tokens = sum(r.total_tokens or 0 for r in records)
    latencies = [r.processing_time_ms / 1000.0 for r in records if r.processing_time_ms is not None]
    latencies.sort()
    import numpy as np
    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    median_lat = float(np.median(latencies)) if latencies else 0.0
    p90_lat = float(np.percentile(latencies, 90)) if latencies else 0.0

    print("\n" + "=" * 80)
    print("TOKEN TELEMETRY & LATENCY:")
    print("=" * 80)
    print(f"Total Input Tokens:            {tot_in:,}")
    print(f"Total Output Tokens:           {tot_out:,}")
    print(f"Total Tokens:                  {tot_tokens:,}")
    print(f"Mean Latency:                  {mean_lat:.2f}s")
    print(f"Median Latency:                {median_lat:.2f}s")
    print(f"P90 Latency:                   {p90_lat:.2f}s")

    print("\nScheme Breakdown:")
    for s_name, sm in summary_report.scheme_metrics.items():
        acc_str = f"{sm.accuracy:.4f}" if sm.accuracy is not None else "N/A"
        print(f"  {sm.scheme:<35} Total={sm.total_cases:2d} | Acc={acc_str} | Correct={sm.correct_predictions:2d}")

    # Save complete metrics json
    metrics_data = {
        "step": "9.2.10.2",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_commit,
        "configuration_fingerprint": fp,
        "classification": {
            "accuracy": cls_m.accuracy,
            "balanced_accuracy": cls_m.balanced_accuracy,
            "macro_precision_all6": cls_m.macro_precision,
            "macro_recall_all6": cls_m.macro_recall,
            "macro_f1_all6": cls_m.macro_f1,
            "macro_precision_active4": macro_prec_active,
            "macro_recall_active4": macro_rec_active,
            "macro_f1_active4": macro_f1_active,
            "weighted_precision": cls_m.weighted_precision,
            "weighted_recall": cls_m.weighted_recall,
            "weighted_f1": cls_m.weighted_f1,
            "per_category": {
                cat: dataclasses.asdict(pcm) for cat, pcm in cls_m.per_category.items()
            },
        },
        "coverage": dataclasses.asdict(cov_m),
        "telemetry": {
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
            "total_tokens": tot_tokens,
            "latency_mean_seconds": mean_lat,
            "latency_median_seconds": median_lat,
            "latency_p90_seconds": p90_lat,
            "peak_ram_mb": peak_ram_mb,
        },
        "scheme_breakdown": {
            s_name: dataclasses.asdict(sm) for s_name, sm in summary_report.scheme_metrics.items()
        },
    }

    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2, default=str)
    print(f"\nSaved metrics to {metrics_json_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
