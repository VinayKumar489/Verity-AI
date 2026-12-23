"""
scripts/run_step_9_2_10_5_full_dev_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.10.5: Full 100-Case DEV Evaluation with Normalized Source Metadata
and Scope-Aware Consistency Logic.

Evaluates the canonical 100 DEV cases against Ollama (qwen3:4b-instruct-2507-q4_K_M)
using frozen configuration fingerprint `ecc66bcea2705ef7`.
Writes results to:
  `data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_5_remediated.jsonl`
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
logger = logging.getLogger("full_100case_step_9_2_10_5_eval")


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
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_10_5_remediated.jsonl"
    metrics_json_path = PROJECT_ROOT / "research" / "tables" / "step_9_2_10_5_metrics.json"

    historical_files = [
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_baseline_top5.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_opt_top3.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_targeted_postremediation_20261110.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_temporal_retrieval_postremediation_20261110.jsonl",
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_40case_expanded_20261110.jsonl",
        baseline_path,
        step_4_path,
    ]

    print("=" * 80)
    print("STEP 9.2.10.5: FULL 100-CASE DEV BENCHMARK EVALUATION (METADATA & NUMERICAL REMEDIATION)")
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

    # ── Phase 3: Integrity Validation & Result Auditing ──────────────────────
    print("\n--- PHASE 3: INTEGRITY VALIDATION & RESULT AUDITING ---")
    assert output_path.exists(), f"Output file does not exist: {output_path}"

    result_records = []
    with open(output_path, encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                result_records.append(json.loads(line_str))

    print(f"Total Results Parsed:       {len(result_records)}")
    assert len(result_records) == 100, f"Expected 100 results, found {len(result_records)}"

    # Check for duplicate case IDs
    seen_ids = set()
    for rec in result_records:
        cid = rec["case_id"]
        assert cid not in seen_ids, f"Duplicate case ID in output: {cid}"
        seen_ids.add(cid)
    assert len(seen_ids) == 100, f"Unique case IDs ({len(seen_ids)}) != 100"

    # Verify execution statuses
    success_count = sum(1 for r in result_records if r.get("execution_status") == "SUCCESS")
    failed_count = sum(1 for r in result_records if r.get("execution_status") != "SUCCESS")
    print(f"Execution Statuses:         Success: {success_count}, Failed: {failed_count}")
    assert failed_count == 0, f"Detected {failed_count} failed case executions!"

    # ── Phase 4: Compute Metrics & Confusion Matrix ──────────────────────────
    print("\n--- PHASE 4: COMPUTE METRICS & CONFUSION MATRIX ---")
    records = runner.load_results(output_path)
    calc = EvaluationMetricsCalculator()
    summary_report = calc.generate_summary_report(records)
    cls_m = summary_report.classification_metrics

    # Active gold categories macro metrics
    active_gold_cats = [cat for cat, m in cls_m.per_category.items() if m.support > 0]
    active_f1s = [cls_m.per_category[cat].f1_score for cat in active_gold_cats]
    active_precs = [cls_m.per_category[cat].precision for cat in active_gold_cats]
    active_recs = [cls_m.per_category[cat].recall for cat in active_gold_cats]
    macro_f1_active = sum(active_f1s) / len(active_f1s) if active_f1s else 0.0
    macro_prec_active = sum(active_precs) / len(active_precs) if active_precs else 0.0
    macro_rec_active = sum(active_recs) / len(active_recs) if active_recs else 0.0

    correct_predictions = sum(1 for r in records if r.predicted_category == r.expected_category)

    print(f"Total Cases:                {cls_m.total_evaluated}")
    print(f"Correct Predictions:        {correct_predictions}")
    print(f"Accuracy:                   {cls_m.accuracy * 100:.2f}%")
    print(f"Balanced Accuracy:          {cls_m.balanced_accuracy * 100:.2f}%")
    print(f"Macro F1 (All 6 Classes):   {cls_m.macro_f1:.4f}")
    print(f"Macro F1 (Active Classes):  {macro_f1_active:.4f}")
    print(f"Weighted Precision:         {cls_m.weighted_precision:.4f}")
    print(f"Weighted Recall:            {cls_m.weighted_recall:.4f}")
    print(f"Weighted F1:                {cls_m.weighted_f1:.4f}")

    print("\n--- Per-Class Performance ---")
    for cls_name, c_m in sorted(cls_m.per_category.items()):
        print(f"  {cls_name:<24} | Supp: {c_m.support:>2} | Prec: {c_m.precision:.4f} | Rec: {c_m.recall:.4f} | F1: {c_m.f1_score:.4f}")

    print("\n--- Scheme-Level Performance ---")
    for scheme_name, s_m in sorted(summary_report.scheme_metrics.items()):
        acc = s_m.correct_predictions / s_m.total_cases if s_m.total_cases > 0 else 0.0
        print(f"  {scheme_name:<30} | Cases: {s_m.total_cases:>2} | Correct: {s_m.correct_predictions:>2} | Acc: {acc * 100:.2f}%")

    # Reconstruct 6x6 confusion matrix
    print("\n--- 6x6 Confusion Matrix (Rows = Gold, Columns = Predicted) ---")
    categories = [
        "SUPPORTED",
        "CONTRADICTED",
        "PARTIALLY_SUPPORTED",
        "INSUFFICIENT_EVIDENCE",
        "CONFLICTING_EVIDENCE",
        "TEMPORALLY_UNDETERMINED",
    ]
    cat_to_idx = {c: i for i, c in enumerate(cls_m.categories)}
    header_str = "Gold \\ Pred"
    print(f"{header_str:<24} " + " ".join(f"{c[:6]:>6}" for c in categories))
    for row_cat in categories:
        r_i = cat_to_idx.get(row_cat)
        row_vals = [cls_m.confusion_matrix[r_i][cat_to_idx[col_cat]] if r_i is not None else 0 for col_cat in categories]
        print(f"{row_cat:<24} " + " ".join(f"{v:>6}" for v in row_vals))

    # ── Phase 5: Comparative Transition Analysis ─────────────────────────────
    print("\n--- PHASE 5: COMPARATIVE TRANSITION ANALYSIS ---")
    baseline_cases = {}
    with open(baseline_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                baseline_cases[d["case_id"]] = d

    step4_cases = {}
    with open(step_4_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                step4_cases[d["case_id"]] = d

    improved_from_base = 0
    regressed_from_base = 0
    preserved_base_correct = 0

    improved_from_step4 = 0
    regressed_from_step4 = 0
    preserved_step4_correct = 0

    for rec in result_records:
        cid = rec["case_id"]
        gold = rec.get("expected_category")
        pred_5 = rec.get("predicted_category")
        pred_b = baseline_cases.get(cid, {}).get("predicted_category")
        pred_4 = step4_cases.get(cid, {}).get("predicted_category")

        # vs Baseline
        if pred_5 == gold and pred_b != gold:
            improved_from_base += 1
        elif pred_5 != gold and pred_b == gold:
            regressed_from_base += 1
        elif pred_5 == gold and pred_b == gold:
            preserved_base_correct += 1

        # vs Step 9.2.10.4
        if pred_5 == gold and pred_4 != gold:
            improved_from_step4 += 1
        elif pred_5 != gold and pred_4 == gold:
            regressed_from_step4 += 1
        elif pred_5 == gold and pred_4 == gold:
            preserved_step4_correct += 1

    print(f"vs Baseline (100-case full):   Improved: {improved_from_base}, Regressed: {regressed_from_base}, Net: +{improved_from_base - regressed_from_base}")
    print(f"vs Step 9.2.10.4 (Phase Remed): Improved: {improved_from_step4}, Regressed: {regressed_from_step4}, Net: +{improved_from_step4 - regressed_from_step4}")

    # Check false CONFLICTING_EVIDENCE count
    false_conflicts_step5 = sum(
        1 for r in result_records
        if r.get("predicted_category") == "CONFLICTING_EVIDENCE" and r.get("expected_category") != "CONFLICTING_EVIDENCE"
    )
    print(f"False CONFLICTING_EVIDENCE: Baseline: 11 -> Step 9.2.10.4: 3 -> Step 9.2.10.5: {false_conflicts_step5}")

    # ── Phase 6: Save Metrics JSON ───────────────────────────────────────────
    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_dict = {
        "git_commit": git_commit,
        "step": "9.2.10.5",
        "description": "Source Metadata Normalization and Numerical Scope-Aware Consistency Remediation",
        "configuration_fingerprint": fp,
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cases": cls_m.total_evaluated,
        "correct_predictions": correct_predictions,
        "accuracy": cls_m.accuracy,
        "balanced_accuracy": cls_m.balanced_accuracy,
        "macro_f1": cls_m.macro_f1,
        "macro_f1_active": macro_f1_active,
        "weighted_precision": cls_m.weighted_precision,
        "weighted_recall": cls_m.weighted_recall,
        "weighted_f1": cls_m.weighted_f1,
        "confusion_matrix": cls_m.confusion_matrix,
        "categories": cls_m.categories,
        "per_class_metrics": {k: dataclasses.asdict(v) for k, v in cls_m.per_category.items()},
        "scheme_metrics": {k: dataclasses.asdict(v) for k, v in summary_report.scheme_metrics.items()},
        "transition_summary_vs_baseline": {
            "improved": improved_from_base,
            "regressed": regressed_from_base,
            "net": improved_from_base - regressed_from_base,
        },
        "transition_summary_vs_step_9_2_10_4": {
            "improved": improved_from_step4,
            "regressed": regressed_from_step4,
            "net": improved_from_step4 - regressed_from_step4,
        },
        "false_conflicts": {
            "baseline": 11,
            "step_9_2_10_4": 3,
            "step_9_2_10_5": false_conflicts_step5,
        },
    }

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(out_dict, f, indent=2)
    print(f"\nMetrics written to: {metrics_json_path}")

    # Compute and verify SHA-256 of new result file
    res_bytes = output_path.read_bytes()
    res_sha = hashlib.sha256(res_bytes).hexdigest()
    print(f"Remediated Evaluation SHA-256: {res_sha}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
