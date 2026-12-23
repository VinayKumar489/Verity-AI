"""
scripts/run_step_9_2_10_6_full_dev_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.10.6: Full 100-Case DEV Evaluation with Condition-Specific Exclusion Precedence
and Multi-Passage Complementary Evidence Aggregation.

Evaluates the canonical 100 DEV cases against Ollama (qwen3:4b-instruct-2507-q4_K_M)
using frozen configuration fingerprint `ecc66bcea2705ef7`.
Writes results to:
  `data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl`
Metrics written to:
  `research/tables/step_9_2_10_6_metrics.json`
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
logger = logging.getLogger("full_100case_step_9_2_10_6_eval")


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
    step_4_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_10_4_remediated.jsonl"
    step_5_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_10_5_remediated.jsonl"
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl"
    metrics_json_path = PROJECT_ROOT / "research" / "tables" / "step_9_2_10_6_metrics.json"

    historical_files = [
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_baseline_top5.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_opt_top3.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_targeted_postremediation_20261110.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_temporal_retrieval_postremediation_20261110.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_40case_expanded_20261110.jsonl",
        baseline_path,
        step_4_path,
        step_5_path,
    ]

    print("=" * 80)
    print("STEP 9.2.10.6: FULL 100-CASE DEV BENCHMARK EVALUATION (EXCLUSION & MULTI-PASSAGE)")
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

    # Step 9.2.10.4 Checksum
    step4_data = step_4_path.read_bytes()
    step4_sha = hashlib.sha256(step4_data).hexdigest()
    print(f"Step 9.2.10.4 SHA-256:      {step4_sha}")
    assert step4_sha == "2f3480ba14977ae112606d0ec66af8216c06e3ee9e1832721aaf2ccb954ea580", f"Step 9.2.10.4 checksum mismatch: {step4_sha}"

    # Step 9.2.10.5 Checksum
    step5_data = step_5_path.read_bytes()
    step5_sha = hashlib.sha256(step5_data).hexdigest()
    print(f"Step 9.2.10.5 SHA-256:      {step5_sha}")
    assert step5_sha == "18cf9bcd499a0679f7af8a2ea9a756f1f01eaffbec94108be475a8ac30235c43", f"Step 9.2.10.5 checksum mismatch: {step5_sha}"

    # Verify DEV partition count
    all_records = load_benchmark_jsonl(dataset_path)
    dev_records = [r for r in all_records if r.split == SplitType.DEV]
    print(f"DEV Records Count:          {len(dev_records)} (Expected: 100)")
    assert len(dev_records) == 100, f"Expected 100 DEV cases, found {len(dev_records)}"

    # Check that historical evaluation files exist and are preserved
    for hf in historical_files:
        assert hf.exists(), f"Historical file missing: {hf}"
        print(f"Historical verified:        {hf.name} ({hf.stat().st_size} bytes)")

    # ── Phase 2: Configuration & Runner Setup ────────────────────────────────
    print("\n--- PHASE 2: CONFIGURATION FREEZE VERIFICATION ---")
    config = EvaluationRunConfig(
        dataset_path=dataset_path,
        output_path=output_path,
        split=SplitType.DEV,
        max_cases=100,
        enable_external_search=False,
    )
    runner = EvaluationRunner(config)
    fp = runner.get_configuration_fingerprint()
    print(f"Pipeline Fingerprint:       {fp}")
    expected_fp = "ecc66bcea2705ef7"
    assert fp == expected_fp, f"Configuration fingerprint mismatch: {fp} != {expected_fp}"
    print("Configuration fingerprint strictly validated against frozen baseline.")

    # ── Phase 3: Benchmark Execution ─────────────────────────────────────────
    print("\n--- PHASE 3: EXECUTING FULL 100-CASE DEV BENCHMARK ---")
    start_time = time.perf_counter()
    summary = runner.run(records=dev_records)
    elapsed_total = time.perf_counter() - start_time
    print(f"\nExecution finished in {elapsed_total:.2f} seconds ({elapsed_total/60:.2f} minutes).")

    # ── Phase 4: Output Validation & Integrity ───────────────────────────────
    print("\n--- PHASE 4: OUTPUT INTEGRITY AUDIT ---")
    assert output_path.exists(), "Output JSONL was not created!"
    with open(output_path, "r", encoding="utf-8") as f:
        output_lines = [json.loads(line) for line in f if line.strip()]

    print(f"Total Output Records:       {len(output_lines)}")
    assert len(output_lines) == 100, f"Expected 100 records, got {len(output_lines)}"

    # Verify all records have valid execution
    success_count = sum(1 for r in output_lines if r.get("execution_status") == "SUCCESS")
    print(f"Successful Executions:      {success_count} / 100")
    assert success_count == 100, f"Some records did not have SUCCESS status: {100 - success_count}"

    out_bytes = output_path.read_bytes()
    out_sha = hashlib.sha256(out_bytes).hexdigest()
    print(f"Remediated Output SHA-256:  {out_sha}")

    # ── Phase 5: Metrics & Confusion Matrix ──────────────────────────────────
    print("\n--- PHASE 5: METRICS COMPUTATION & COMPARISON ---")
    calc = EvaluationMetricsCalculator()
    metrics = calc.compute_metrics(output_lines)

    print(f"\nOVERALL ACCURACY:           {metrics.accuracy * 100:.2f}%")
    print(f"BALANCED ACCURACY:          {metrics.balanced_accuracy * 100:.2f}%")
    print(f"ACTIVE-CLASS MACRO F1:      {metrics.macro_f1_active:.4f}")
    print(f"WEIGHTED F1:                {metrics.weighted_f1:.4f}")

    print("\n--- CONFUSION MATRIX (Row=Gold, Col=Pred) ---")
    active_labels = sorted(metrics.active_labels)
    header = f"{'Gold \\ Pred':<24} | " + " | ".join(f"{lbl:<6}" for lbl in active_labels)
    print(header)
    print("-" * len(header))
    for gold_lbl in active_labels:
        row_counts = [str(metrics.confusion_matrix.get(gold_lbl, {}).get(pred_lbl, 0)) for pred_lbl in active_labels]
        print(f"{gold_lbl:<24} | " + " | ".join(f"{c:<6}" for c in row_counts))

    print("\n--- PER-CLASS METRICS ---")
    print(f"{'Class':<24} | {'Prec':<8} | {'Recall':<8} | {'F1':<8} | {'Support':<8}")
    print("-" * 65)
    for lbl in active_labels:
        cm = metrics.class_metrics.get(lbl)
        if cm:
            print(f"{lbl:<24} | {cm.precision:<8.4f} | {cm.recall:<8.4f} | {cm.f1_score:<8.4f} | {cm.support:<8}")

    # Save metrics JSON
    metrics_dict = {
        "step": "9.2.10.6",
        "description": "Condition-Specific Exclusion Precedence and Multi-Passage Complementary Aggregation",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit,
        "configuration_fingerprint": fp,
        "output_file": str(output_path.name),
        "output_sha256": out_sha,
        "total_cases": len(output_lines),
        "accuracy": round(metrics.accuracy, 4),
        "balanced_accuracy": round(metrics.balanced_accuracy, 4),
        "macro_f1_all": round(metrics.macro_f1_all, 4),
        "macro_f1_active": round(metrics.macro_f1_active, 4),
        "weighted_precision": round(metrics.weighted_precision, 4),
        "weighted_recall": round(metrics.weighted_recall, 4),
        "weighted_f1": round(metrics.weighted_f1, 4),
        "active_labels": active_labels,
        "class_metrics": {
            lbl: {
                "precision": round(cm.precision, 4),
                "recall": round(cm.recall, 4),
                "f1_score": round(cm.f1_score, 4),
                "support": cm.support,
            }
            for lbl, cm in metrics.class_metrics.items()
        },
        "confusion_matrix": metrics.confusion_matrix,
        "historical_comparison": {
            "step_9_2_10_2_baseline": {
                "accuracy": 0.4700,
                "balanced_accuracy": 0.4904,
                "macro_f1_active": 0.4192,
                "weighted_f1": 0.4851,
            },
            "step_9_2_10_4_phase_remediated": {
                "accuracy": 0.5200,
                "balanced_accuracy": 0.5875,
                "macro_f1_active": 0.4632,
                "weighted_f1": 0.5312,
            },
            "step_9_2_10_5_metadata_remediated": {
                "accuracy": 0.5300,
                "balanced_accuracy": 0.5975,
                "macro_f1_active": 0.4758,
                "weighted_f1": 0.5420,
            },
        },
    }
    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"\nMetrics written to: {metrics_json_path}")

    # Re-verify baseline invariance
    with open(dataset_path, "rb") as f:
        final_bench = hashlib.sha256(f.read()).hexdigest()
    assert final_bench == bench_sha, "Benchmark was mutated!"

    with open(baseline_path, "rb") as f:
        final_base = hashlib.sha256(f.read()).hexdigest()
    assert final_base == base_sha, "Baseline 100-case was mutated!"

    with open(step_4_path, "rb") as f:
        final_step4 = hashlib.sha256(f.read()).hexdigest()
    assert final_step4 == step4_sha, "Step 9.2.10.4 was mutated!"

    with open(step_5_path, "rb") as f:
        final_step5 = hashlib.sha256(f.read()).hexdigest()
    assert final_step5 == step5_sha, "Step 9.2.10.5 was mutated!"

    print("All baseline checksums strictly preserved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

