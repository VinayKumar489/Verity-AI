"""
scripts/run_step_9_2_10_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.10: Expanded Representative 40-Case DEV Evaluation.
Evaluates 40 representative DEV benchmark cases across all 5 schemes using Ollama
(qwen3:4b-instruct-2507-q4_K_M) with Top-3 Compact Schema, Reference-Date-Aware
retrieval, Scheme Isolation, and Native Token Telemetry.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Force Ollama provider configuration
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["OLLAMA_TIMEOUT"] = "240.0"

from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.evaluation.metrics import EvaluationMetricsCalculator
from scripts.select_step_9_2_10_cohort import select_cohort

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("expanded_dev_eval")


def get_git_commit() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_40case_expanded_20261110.jsonl"
    metrics_json_path = PROJECT_ROOT / "research" / "tables" / "step_9_2_10_metrics.json"

    historical_files = [
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_baseline_top5.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_opt_top3.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_targeted_postremediation_20261110.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_temporal_retrieval_postremediation_20261110.jsonl",
    ]

    print("=" * 80)
    print("STEP 9.2.10: EXPANDED REPRESENTATIVE 40-CASE DEV EVALUATION")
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
    print(f"Benchmark Dataset Checksum: {bench_checksum}")
    assert bench_checksum == "2721e4c1d37ed9de", f"Benchmark checksum mismatch: {bench_checksum}"

    # Select Cohort
    cohort_ids, cohort_records = select_cohort()
    print(f"Selected Cohort Size:       {len(cohort_ids)} cases across 5 schemes")
    assert len(cohort_ids) == 40, f"Expected 40 cases, got {len(cohort_ids)}"

    # Invariance: Ensure zero TEST split access
    for r in cohort_records:
        assert r["split"] == "DEV", f"Case {r['case_id']} is not DEV!"

    # Invariance: Output path must not collide with historical results
    for hf in historical_files:
        assert output_path != hf, f"Output path collides with historical file: {hf}"

    if output_path.exists():
        print(f"Note: Target output {output_path.name} exists; removing for clean run.")
        output_path.unlink()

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
        case_ids=cohort_ids,
        limit=40,
        batch_size=10,
        top_n_evidence=3,
        compact_schema=True,
        provider="ollama",
        model="qwen3:4b-instruct-2507-q4_K_M",
        temperature=0.0,
        timeout=240.0,
        max_retries=0,
    )

    runner = EvaluationRunner(config=config)
    fp = runner.get_configuration_fingerprint()
    print(f"Configuration Fingerprint:  {fp.get('fingerprint_hash')} (Prompt FP: {fp.get('prompt_fingerprint')})")

    # ── Phase 2: Execution ───────────────────────────────────────────────────
    print("\n--- PHASE 2: EXECUTING 40-CASE EVALUATION ---")
    start_eval_time = time.perf_counter()
    manifest = runner.run_evaluation()
    elapsed = time.perf_counter() - start_eval_time

    print(f"\nEvaluation completed in {elapsed:.2f}s ({elapsed/60:.2f} min)")
    print(f"Total Cases Executed: {manifest.total_cases_executed}")
    print(f"Successful Cases:     {manifest.successful_cases}")
    print(f"Failed Cases:         {manifest.failed_cases}")
    assert output_path.exists(), f"Output file was not created: {output_path}"

    # ── Phase 3: Metrics Calculation & Integrity Analysis ───────────────────
    print("\n--- PHASE 3: COMPUTING COMPREHENSIVE METRICS ---")
    records = runner.load_results(output_path)
    print(f"Loaded {len(records)} evaluation result records.")

    calc = EvaluationMetricsCalculator()
    summary_report = calc.generate_summary_report(records)

    cls_m = summary_report.classification
    cov_m = summary_report.coverage
    perf_m = summary_report.performance

    print("\n" + "=" * 80)
    print("CLASSIFICATION METRICS:")
    print("=" * 80)
    print(f"Accuracy:          {cls_m.accuracy:.4f} ({cls_m.accuracy*100:.2f}%)")
    print(f"Balanced Accuracy: {cls_m.balanced_accuracy:.4f}")
    print(f"Macro Precision:   {cls_m.macro_precision:.4f}")
    print(f"Macro Recall:      {cls_m.macro_recall:.4f}")
    print(f"Macro F1:          {cls_m.macro_f1:.4f}")
    print(f"Weighted F1:       {cls_m.weighted_f1:.4f}")

    print("\nPer-Class Metrics:")
    for cat, pcm in cls_m.per_category.items():
        if pcm.support > 0 or pcm.predicted_count > 0:
            print(f"  {cat:<24} Support={pcm.support:2d} | Pred={pcm.predicted_count:2d} | TP={pcm.true_positives:2d} | P={pcm.precision:.4f} | R={pcm.recall:.4f} | F1={pcm.f1_score:.4f}")

    print("\nConfusion Matrix (Rows: Expected, Columns: Predicted):")
    cols = cls_m.confusion_matrix.get("categories", [])
    matrix = cls_m.confusion_matrix.get("matrix", [])
    header = "Expected \\ Pred".ljust(24) + "".join(f"{c[:8]:>10}" for c in cols)
    print(header)
    for i, row in enumerate(matrix):
        exp_name = cols[i] if i < len(cols) else f"Row {i}"
        row_str = f"{exp_name:<24}" + "".join(f"{val:>10}" for val in row)
        print(row_str)

    print("\n" + "=" * 80)
    print("OPERATIONAL RELIABILITY & COVERAGE METRICS:")
    print("=" * 80)
    print(f"Total Cases:                   {cov_m.total_records}")
    print(f"Successful Cases:              {cov_m.successful_records}")
    print(f"Failed Cases:                  {cov_m.failed_records}")
    print(f"Timed-out Cases:               {cov_m.timed_out_records}")
    print(f"Completion Rate:               {cov_m.completion_rate:.4f} ({cov_m.completion_rate*100:.2f}%)")
    print(f"Correct Yield (Coverage-Adj):  {cov_m.coverage_adjusted_correct_yield:.4f} ({cov_m.coverage_adjusted_correct_yield*100:.2f}%)")

    print("\n" + "=" * 80)
    print("PERFORMANCE & TOKEN TELEMETRY:")
    print("=" * 80)
    # Collect token statistics from records
    tot_in = sum(r.input_tokens or 0 for r in records)
    tot_out = sum(r.output_tokens or 0 for r in records)
    tot_tokens = sum(r.total_tokens or 0 for r in records)
    print(f"Total Input Tokens:            {tot_in:,}")
    print(f"Total Output Tokens:           {tot_out:,}")
    print(f"Total Tokens:                  {tot_tokens:,}")
    if perf_m.latency_seconds:
        print(f"Mean Latency:                  {perf_m.latency_seconds.mean:.2f}s")
        print(f"Median Latency:                {perf_m.latency_seconds.median:.2f}s")
        print(f"P90 Latency:                   {perf_m.latency_seconds.p90:.2f}s")

    print("\nScheme Breakdown:")
    for sm in summary_report.scheme_breakdown:
        print(f"  {sm.scheme:<35} Total={sm.total_records:2d} | Acc={sm.accuracy:.4f} | Mean Latency={sm.mean_latency_seconds:.2f}s")

    # Save metrics JSON
    metrics_data = {
        "step": "9.2.10",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_commit,
        "configuration_fingerprint": fp,
        "summary": dataclasses.asdict(summary_report),
        "tokens": {
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
            "total_tokens": tot_tokens,
        },
    }
    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2, default=str)
    print(f"\nSaved metrics to {metrics_json_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
