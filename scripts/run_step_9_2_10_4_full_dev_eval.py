"""
scripts/run_step_9_2_10_4_full_dev_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.10.4: Full 100-Case DEV Evaluation with Remediated D4/D8 Phase-Aware Verification Pipeline.

Evaluates the canonical 100 DEV cases against Ollama (qwen3:4b-instruct-2507-q4_K_M)
using frozen configuration fingerprint `ecc66bcea2705ef7`.
Writes results to a new non-colliding file:
  `data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_4_remediated.jsonl`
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

os.environ["LLM_PROVIDER"] = "ollama"
os.environ["OLLAMA_TIMEOUT"] = "240.0"

from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner, load_benchmark_jsonl
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.evaluation.metrics import EvaluationMetricsCalculator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("full_100case_step_9_2_10_4_eval")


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
    baseline_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_full_20261110.jsonl"
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_10_4_remediated.jsonl"
    metrics_json_path = PROJECT_ROOT / "research" / "tables" / "step_9_2_10_4_metrics.json"

    historical_files = [
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_baseline_top5.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_opt_top3.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_targeted_postremediation_20261110.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_temporal_retrieval_postremediation_20261110.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_40case_expanded_20261110.jsonl",
        baseline_path,
    ]

    print("=" * 80)
    print("STEP 9.2.10.4: FULL 100-CASE DEV BENCHMARK EVALUATION (REMEDIATED)")
    print("=" * 80)

    # ── Phase 1: Preflight Verification ──────────────────────────────────────
    print("\n--- PHASE 1: PREFLIGHT VERIFICATION ---")
    git_commit = get_git_commit()
    print(f"Current Git Commit:         {git_commit}")

    # Benchmark Checksum
    bench_data = dataset_path.read_bytes()
    bench_sha = hashlib.sha256(bench_data).hexdigest()
    bench_checksum = bench_sha[:16]
    print(f"Benchmark Dataset Checksum: {bench_checksum} (SHA-256: {bench_sha})")
    assert bench_checksum == "2721e4c1d37ed9de", f"Benchmark checksum mismatch: {bench_checksum}"

    # Baseline Checksum
    base_data = baseline_path.read_bytes()
    base_sha = hashlib.sha256(base_data).hexdigest()
    print(f"Baseline 100-case SHA-256:  {base_sha}")
    assert base_sha == "415a372068627d9f22e6972d50d4c2177d087fd8ba785d18e97aeee3394c8cf7", f"Baseline checksum mismatch: {base_sha}"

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
        batch_size=1,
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
    print("CLASSIFICATION METRICS (100 CANONICAL DEV CASES - STEP 9.2.10.4):")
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
    print(f"{'Category':<25} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<8}")
    print("-" * 65)
    for cat, m in cls_m.per_category.items():
        print(f"{cat:<25} {m.precision:<10.4f} {m.recall:<10.4f} {m.f1_score:<10.4f} {m.support:<8d}")

    # Per-Scheme Breakdown
    print("\nPer-Scheme Accuracy:")
    print(f"{'Scheme':<30} {'Correct':<10} {'Total':<10} {'Accuracy':<10}")
    print("-" * 60)
    for s_name, s_m in sorted(summary_report.scheme_metrics.items()):
        acc = s_m.correct_predictions / s_m.total_cases if s_m.total_cases > 0 else 0.0
        print(f"{s_name:<30} {s_m.correct_predictions:<10d} {s_m.total_cases:<10d} {acc:<10.4f}")

    # Token Telemetry
    print("\nToken Telemetry (100 Cases):")
    total_tokens = sum(r.total_tokens for r in records if r.total_tokens is not None)
    input_tokens = sum(r.input_tokens for r in records if r.input_tokens is not None)
    output_tokens = sum(r.output_tokens for r in records if r.output_tokens is not None)
    print(f"Total Tokens:              {total_tokens:,}")
    print(f"Input Tokens:              {input_tokens:,}")
    print(f"Output Tokens:             {output_tokens:,}")
    print(f"Mean Tokens per Case:      {total_tokens / len(records):.1f}")

    # Latency Telemetry
    durations = [r.processing_time_ms / 1000.0 for r in records if r.processing_time_ms is not None]
    if durations:
        mean_dur = sum(durations) / len(durations)
        durations_sorted = sorted(durations)
        p50 = durations_sorted[len(durations_sorted) // 2]
        p95 = durations_sorted[int(len(durations_sorted) * 0.95)]
        print(f"\nLatency Telemetry:")
        print(f"Mean Latency:              {mean_dur:.2f}s")
        print(f"Median (P50) Latency:      {p50:.2f}s")
        print(f"P95 Latency:               {p95:.2f}s")

    # Serialize complete metrics to JSON
    metrics_export = {
        "step": "9.2.10.4",
        "description": "Full 100-Case DEV Evaluation with Remediated D4/D8 Temporal Phase Evolution",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit,
        "configuration_fingerprint": fp,
        "dataset_checksum": bench_checksum,
        "dataset_sha256": bench_sha,
        "output_file": str(output_path.name),
        "total_records": len(records),
        "execution_summary": {
            "total_executed": manifest.total_cases_executed,
            "successful": manifest.successful_cases,
            "failed": manifest.failed_cases,
            "skipped": manifest.skipped_cases,
            "elapsed_seconds": round(elapsed, 2),
            "peak_ram_mb": round(peak_ram_mb, 1),
        },
        "classification_metrics": {
            "accuracy": round(cls_m.accuracy, 4),
            "balanced_accuracy": round(cls_m.balanced_accuracy, 4),
            "macro_precision_all6": round(cls_m.macro_precision, 4),
            "macro_recall_all6": round(cls_m.macro_recall, 4),
            "macro_f1_all6": round(cls_m.macro_f1, 4),
            "weighted_precision": round(cls_m.weighted_precision, 4),
            "weighted_recall": round(cls_m.weighted_recall, 4),
            "weighted_f1": round(cls_m.weighted_f1, 4),
            "macro_precision_active4": round(macro_prec_active, 4),
            "macro_recall_active4": round(macro_rec_active, 4),
            "macro_f1_active4": round(macro_f1_active, 4),
            "per_category": {
                cat: {
                    "precision": round(m.precision, 4),
                    "recall": round(m.recall, 4),
                    "f1_score": round(m.f1_score, 4),
                    "support": m.support,
                }
                for cat, m in cls_m.per_category.items()
            },
        },
        "confusion_matrix": cls_m.confusion_matrix,
        "per_scheme_metrics": {
            s_name: {
                "correct": s_m.correct_predictions,
                "total": s_m.total_cases,
                "accuracy": round(s_m.correct_predictions / s_m.total_cases, 4) if s_m.total_cases > 0 else 0.0,
            }
            for s_name, s_m in summary_report.scheme_metrics.items()
        },
        "tokens": {
            "total": total_tokens,
            "input": input_tokens,
            "output": output_tokens,
            "mean_per_case": round(total_tokens / len(records), 1),
        },
        "latency": {
            "mean_seconds": round(mean_dur, 2) if durations else 0.0,
            "p50_seconds": round(p50, 2) if durations else 0.0,
            "p95_seconds": round(p95, 2) if durations else 0.0,
        },
    }

    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_json_path, "w", encoding="utf-8") as mf:
        json.dump(metrics_export, mf, indent=2)
    print(f"\nMetrics saved to:          {metrics_json_path}")

    # Comparison with Step 9.2.10.2 baseline
    print("\n" + "=" * 80)
    print("COMPARISON WITH STEP 9.2.10.2 BASELINE (100 DEV CASES):")
    print("=" * 80)
    print(f"{'Metric':<30} {'Baseline':<12} {'Step 9.2.10.4':<15} {'Delta'}")
    print("-" * 65)
    baseline_acc = 0.4700
    baseline_bal = 0.5095
    baseline_f1_active = 0.4324
    baseline_f1_all6 = 0.2883

    print(f"{'Accuracy':<30} {baseline_acc*100:<11.2f}% {cls_m.accuracy*100:<14.2f}% {((cls_m.accuracy - baseline_acc)*100):+.2f}%")
    print(f"{'Balanced Accuracy':<30} {baseline_bal:<12.4f} {cls_m.balanced_accuracy:<15.4f} {(cls_m.balanced_accuracy - baseline_bal):+.4f}")
    print(f"{'Macro F1 (Active 4)':<30} {baseline_f1_active:<12.4f} {macro_f1_active:<15.4f} {(macro_f1_active - baseline_f1_active):+.4f}")
    print(f"{'Macro F1 (All 6)':<30} {baseline_f1_all6:<12.4f} {cls_m.macro_f1:<15.4f} {(cls_m.macro_f1 - baseline_f1_all6):+.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

