"""
scripts/run_step_9_2_11_5_2_a3_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.11.5.2: Controlled A3 Phase-Aware Policy Contradiction Ablation Execution.
Evaluates the canonical 100 DEV benchmark cases against Ollama (qwen3:4b-instruct-2507-q4_K_M)
under two fresh full runs:
  - Arm A0: enable_phase_aware_contradiction_handling=True (Control)
  - Arm A3: enable_phase_aware_contradiction_handling=False (Ablation)

Writes:
  - Evaluation JSONL A0: data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_5_2_A0_phase_aware_enabled.jsonl
  - Evaluation JSONL A3: data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_5_2_A3_phase_aware_disabled.jsonl
  - Research report: research/reports/step_9_2_11_5_2_A3_controlled_ablation_report.md
  - Experiment manifest: research/reports/step_9_2_11_5_2_A3_experiment_manifest.json
  - Paired comparison: research/reports/step_9_2_11_5_2_A3_paired_comparison.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["LLM_PROVIDER"] = "ollama"
os.environ["LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"
os.environ["OLLAMA_TIMEOUT"] = "240.0"

from verity.config import get_settings
get_settings.cache_clear()

from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner, load_benchmark_jsonl
from verity.evaluation.eval_runner_schema import EvaluationRunConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("a3_phase_ablation_eval")

CLASSES = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "CONFLICTING_EVIDENCE",
    "TEMPORALLY_UNDETERMINED",
]

PREDEFINED_PHASE_CASES = [
    "BENCH-CSS-007", "BENCH-CSS-012", "BENCH-CSS-013",
    "BENCH-PMK-001", "BENCH-PMK-002", "BENCH-PMK-007", "BENCH-PMK-008", "BENCH-PMK-009",
    "BENCH-PMK-010", "BENCH-PMK-014", "BENCH-PMK-015", "BENCH-PMK-016",
    "BENCH-PMU-003", "BENCH-PMU-004", "BENCH-PMU-005", "BENCH-PMU-006", "BENCH-PMU-011",
    "BENCH-PMU-012", "BENCH-PMU-013", "BENCH-PMU-014", "BENCH-PMU-015", "BENCH-PMU-016",
    "BENCH-PMU-018", "BENCH-PMU-019", "BENCH-PMU-020"
]


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT)).decode().strip()
    except Exception:
        return "UNKNOWN"


def compute_metrics(records: list[dict], total_benchmark: int = 100) -> dict:
    total_completed = len(records)
    correct = 0
    cm = {g: {p: 0 for p in CLASSES} for g in CLASSES}
    schemes = {
        "PM-KISAN": {"total": 0, "correct": 0},
        "PM-JAY": {"total": 0, "correct": 0},
        "PMAY-U": {"total": 0, "correct": 0},
        "PMUY": {"total": 0, "correct": 0},
        "CSSS": {"total": 0, "correct": 0},
    }

    gold_contra_as_supp = 0
    gold_supp_as_contra = 0

    total_tokens = 0
    input_tokens = 0
    output_tokens = 0
    processing_times = []

    for r in records:
        g = r.get("expected_category")
        p = r.get("predicted_category")
        s = r.get("scheme")

        if s in schemes:
            schemes[s]["total"] += 1

        if g in cm and p in cm[g]:
            cm[g][p] += 1
        if g == p:
            correct += 1
            if s in schemes:
                schemes[s]["correct"] += 1

        if g == "CONTRADICTED" and p == "SUPPORTED":
            gold_contra_as_supp += 1
        if g == "SUPPORTED" and p == "CONTRADICTED":
            gold_supp_as_contra += 1

        if r.get("total_tokens") is not None:
            total_tokens += r["total_tokens"]
        if r.get("input_tokens") is not None:
            input_tokens += r["input_tokens"]
        if r.get("output_tokens") is not None:
            output_tokens += r["output_tokens"]
        if r.get("processing_time_ms") is not None:
            processing_times.append(r["processing_time_ms"])

    accuracy_completed = correct / total_completed if total_completed > 0 else 0.0
    accuracy_benchmark = correct / total_benchmark if total_benchmark > 0 else 0.0

    per_class = {}
    active_classes = []
    for c in CLASSES:
        tp = cm[c][c]
        pred_total = sum(cm[g][c] for g in CLASSES)
        gold_total = sum(cm[c][p] for p in CLASSES)

        prec = tp / pred_total if pred_total > 0 else 0.0
        rec = tp / gold_total if gold_total > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        if gold_total > 0:
            active_classes.append(c)

        per_class[c] = {
            "true_positives": tp,
            "predicted_total": pred_total,
            "gold_total": gold_total,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    macro_f1_active = (
        sum(per_class[c]["f1"] for c in active_classes) / len(active_classes) if active_classes else 0.0
    )
    macro_prec_active = (
        sum(per_class[c]["precision"] for c in active_classes) / len(active_classes) if active_classes else 0.0
    )
    macro_rec_active = (
        sum(per_class[c]["recall"] for c in active_classes) / len(active_classes) if active_classes else 0.0
    )
    balanced_acc = macro_rec_active

    macro_f1_all = sum(per_class[c]["f1"] for c in CLASSES) / len(CLASSES)

    weighted_f1 = (
        sum(per_class[c]["f1"] * per_class[c]["gold_total"] for c in CLASSES) / total_completed
        if total_completed > 0
        else 0.0
    )
    weighted_prec = (
        sum(per_class[c]["precision"] * per_class[c]["gold_total"] for c in CLASSES) / total_completed
        if total_completed > 0
        else 0.0
    )
    weighted_rec = (
        sum(per_class[c]["recall"] * per_class[c]["gold_total"] for c in CLASSES) / total_completed
        if total_completed > 0
        else 0.0
    )

    scheme_metrics = {}
    for s, data in schemes.items():
        s_acc = data["correct"] / data["total"] if data["total"] > 0 else 0.0
        scheme_metrics[s] = {
            "total": data["total"],
            "correct": data["correct"],
            "accuracy": round(s_acc, 4),
        }

    processing_times.sort()
    mean_lat = sum(processing_times) / len(processing_times) if processing_times else 0.0
    median_lat = processing_times[len(processing_times) // 2] if processing_times else 0.0

    return {
        "total_cases_completed": total_completed,
        "total_cases_benchmark": total_benchmark,
        "correct_predictions": correct,
        "accuracy_completed": round(accuracy_completed, 4),
        "accuracy_benchmark": round(accuracy_benchmark, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "macro_precision_active": round(macro_prec_active, 4),
        "macro_recall_active": round(macro_rec_active, 4),
        "macro_f1_active": round(macro_f1_active, 4),
        "macro_f1_all": round(macro_f1_all, 4),
        "weighted_precision": round(weighted_prec, 4),
        "weighted_recall": round(weighted_rec, 4),
        "weighted_f1": round(weighted_f1, 4),
        "supported_precision": per_class["SUPPORTED"]["precision"],
        "supported_recall": per_class["SUPPORTED"]["recall"],
        "contradicted_precision": per_class["CONTRADICTED"]["precision"],
        "contradicted_recall": per_class["CONTRADICTED"]["recall"],
        "false_conflicts": sum(cm[g]["CONFLICTING_EVIDENCE"] for g in CLASSES if g != "CONFLICTING_EVIDENCE"),
        "false_insufficient": sum(cm[g]["INSUFFICIENT_EVIDENCE"] for g in CLASSES if g != "INSUFFICIENT_EVIDENCE"),
        "false_positive_supported_for_gold_contradicted": gold_contra_as_supp,
        "per_class": per_class,
        "confusion_matrix": cm,
        "scheme_metrics": scheme_metrics,
        "token_usage": {
            "total_tokens": total_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
        "latency_ms": {
            "mean": round(mean_lat, 2),
            "median": round(median_lat, 2),
        },
    }


def compute_paired_contingency(records_a0: list[dict], records_a3: list[dict]) -> dict:
    a0_by_id = {r["case_id"]: r for r in records_a0}
    a3_by_id = {r["case_id"]: r for r in records_a3}

    a = 0  # Both correct
    b = 0  # A0 correct, A3 incorrect (Regression)
    c = 0  # A0 incorrect, A3 correct (Rescue)
    d = 0  # Both incorrect

    regressions = []
    rescues = []
    unchanged_correct = []
    unchanged_incorrect = []
    changed_incorrect = []

    for cid, r_a0 in a0_by_id.items():
        r_a3 = a3_by_id[cid]
        gold = r_a0["expected_category"]
        p_a0 = r_a0["predicted_category"]
        p_a3 = r_a3["predicted_category"]

        corr_a0 = (p_a0 == gold)
        corr_a3 = (p_a3 == gold)

        item = {
            "case_id": cid,
            "scheme": r_a0.get("scheme"),
            "expected_category": gold,
            "a0_prediction": p_a0,
            "a3_prediction": p_a3,
            "a0_correct": corr_a0,
            "a3_correct": corr_a3,
        }

        if corr_a0 and corr_a3:
            a += 1
            unchanged_correct.append(item)
        elif corr_a0 and not corr_a3:
            b += 1
            regressions.append(item)
        elif not corr_a0 and corr_a3:
            c += 1
            rescues.append(item)
        else:
            d += 1
            if p_a0 == p_a3:
                unchanged_incorrect.append(item)
            else:
                changed_incorrect.append(item)

    n_discordant = b + c
    if n_discordant > 0:
        # Continuity-corrected McNemar Chi-Square
        mcnemar_chi2 = ((abs(b - c) - 1.0) ** 2) / n_discordant
        mcnemar_p_chi2 = 1.0 - stats.chi2.cdf(mcnemar_chi2, df=1)
        # Exact two-sided Binomial Test
        binom_res = stats.binomtest(k=b, n=n_discordant, p=0.5, alternative="two-sided")
        exact_p = binom_res.pvalue
    else:
        mcnemar_chi2 = 0.0
        mcnemar_p_chi2 = 1.0
        exact_p = 1.0

    n = len(records_a0)
    p1 = (a + b) / n
    p2 = (a + c) / n
    delta = p2 - p1  # A3 - A0

    # Newcombe paired confidence interval for difference between paired proportions
    z = 1.959963984540054
    l1 = (2 * n * p1 + z * z - z * math.sqrt(z * z + 4 * n * p1 * (1 - p1))) / (2 * (n + z * z))
    u1 = (2 * n * p1 + z * z + z * math.sqrt(z * z + 4 * n * p1 * (1 - p1))) / (2 * (n + z * z))
    l2 = (2 * n * p2 + z * z - z * math.sqrt(z * z + 4 * n * p2 * (1 - p2))) / (2 * (n + z * z))
    u2 = (2 * n * p2 + z * z + z * math.sqrt(z * z + 4 * n * p2 * (1 - p2))) / (2 * (n + z * z))

    denom = 2 * math.sqrt(p1 * (1 - p1) * p2 * (1 - p2)) if (p1 > 0 and p1 < 1 and p2 > 0 and p2 < 1) else 1.0
    phi = (a * d - b * c) / (n * n * denom) if denom != 0 else 0.0

    diff_l = delta - z * math.sqrt(
        (p1 * (1 - p1) + p2 * (1 - p2) - 2 * phi * math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))) / n
    )
    diff_u = delta + z * math.sqrt(
        (p1 * (1 - p1) + p2 * (1 - p2) - 2 * phi * math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))) / n
    )

    return {
        "contingency_table": {
            "both_correct_a": a,
            "a0_correct_a3_wrong_b": b,
            "a0_wrong_a3_correct_c": c,
            "both_wrong_d": d,
            "total": n,
            "discordant_pairs": n_discordant,
        },
        "mcnemar": {
            "chi2_corrected": round(mcnemar_chi2, 4),
            "p_value_chi2": round(mcnemar_p_chi2, 6),
            "exact_binomial_p": round(exact_p, 6),
            "is_statistically_significant": exact_p < 0.05,
        },
        "effect_size": {
            "accuracy_a0": round(p1, 4),
            "accuracy_a3": round(p2, 4),
            "delta_accuracy": round(delta, 4),
            "delta_pp": round(delta * 100.0, 2),
            "ci_95_lower": round(diff_l * 100.0, 2),
            "ci_95_upper": round(diff_u * 100.0, 2),
        },
        "transitions": {
            "regressions": regressions,
            "rescues": rescues,
            "unchanged_correct": unchanged_correct,
            "unchanged_incorrect": unchanged_incorrect,
            "changed_incorrect": changed_incorrect,
        },
    }


def analyze_phase_cohort(records_a0: list[dict], records_a3: list[dict]) -> dict:
    a0_by_id = {r["case_id"]: r for r in records_a0}
    a3_by_id = {r["case_id"]: r for r in records_a3}

    cohort_results = []
    a0_correct = 0
    a3_correct = 0

    for cid in PREDEFINED_PHASE_CASES:
        r_a0 = a0_by_id[cid]
        r_a3 = a3_by_id[cid]
        gold = r_a0["expected_category"]
        p_a0 = r_a0["predicted_category"]
        p_a3 = r_a3["predicted_category"]
        scheme = r_a0.get("scheme")

        m_a0 = (p_a0 == gold)
        m_a3 = (p_a3 == gold)

        if m_a0:
            a0_correct += 1
        if m_a3:
            a3_correct += 1

        sig_a0 = r_a0.get("module_signals", {})
        sig_a3 = r_a3.get("module_signals", {})
        d4_a0 = sig_a0.get("contradiction", {})
        d4_a3 = sig_a3.get("contradiction", {})

        conf_a0 = d4_a0.get("conflicts", [])
        conf_a3 = d4_a3.get("conflicts", [])

        # Check D8 unresolved conflict status in reasons
        reasons_a0 = r_a0.get("decision_reasons", [])
        reasons_a3 = r_a3.get("decision_reasons", [])
        d8_high_a0 = any("unresolved high-severity contradictions" in str(reason) for reason in reasons_a0)
        d8_high_a3 = any("unresolved high-severity contradictions" in str(reason) for reason in reasons_a3)

        if m_a0 and not m_a3:
            trans = "REGRESSION"
        elif not m_a0 and m_a3:
            trans = "RESCUE"
        elif not m_a0 and not m_a3 and p_a0 != p_a3:
            trans = "CHANGED_INCORRECT"
        else:
            trans = "UNCHANGED"

        cohort_results.append({
            "case_id": cid,
            "scheme": scheme,
            "expected_category": gold,
            "a0_prediction": p_a0,
            "a3_prediction": p_a3,
            "a0_correct": m_a0,
            "a3_correct": m_a3,
            "d4_conflicts_a0": len(conf_a0),
            "d4_conflicts_a3": len(conf_a3),
            "d4_conflict_types_a0": [c.get("conflict_type") for c in conf_a0],
            "d4_conflict_types_a3": [c.get("conflict_type") for c in conf_a3],
            "d4_severities_a0": [c.get("severity") for c in conf_a0],
            "d4_severities_a3": [c.get("severity") for c in conf_a3],
            "d8_unresolved_high_a0": d8_high_a0,
            "d8_unresolved_high_a3": d8_high_a3,
            "transition": trans,
            "retrieved_evidence_ids": r_a0.get("retrieved_evidence_ids", []),
        })

    return {
        "total_cases": len(PREDEFINED_PHASE_CASES),
        "a0_correct": a0_correct,
        "a3_correct": a3_correct,
        "a0_accuracy": round(a0_correct / len(PREDEFINED_PHASE_CASES), 4),
        "a3_accuracy": round(a3_correct / len(PREDEFINED_PHASE_CASES), 4),
        "delta_pp": round((a3_correct - a0_correct) / len(PREDEFINED_PHASE_CASES) * 100.0, 2),
        "cases": cohort_results,
    }


def main() -> int:
    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    sources_path = PROJECT_ROOT / "data" / "sources.csv"
    faiss_path = PROJECT_ROOT / "data" / "vector_store" / "faiss.index"
    chunks_path = PROJECT_ROOT / "data" / "vector_store" / "chunks.json"

    a0_result_path = (
        PROJECT_ROOT
        / "data"
        / "evaluation"
        / "results"
        / "eval_dev_ollama_100case_step_9_2_11_5_2_A0_phase_aware_enabled.jsonl"
    )
    a3_result_path = (
        PROJECT_ROOT
        / "data"
        / "evaluation"
        / "results"
        / "eval_dev_ollama_100case_step_9_2_11_5_2_A3_phase_aware_disabled.jsonl"
    )
    paired_comparison_path = PROJECT_ROOT / "research" / "reports" / "step_9_2_11_5_2_A3_paired_comparison.json"
    manifest_output_path = PROJECT_ROOT / "research" / "reports" / "step_9_2_11_5_2_A3_experiment_manifest.json"
    report_output_path = PROJECT_ROOT / "research" / "reports" / "step_9_2_11_5_2_A3_controlled_ablation_report.md"

    print("=" * 90)
    print("STEP 9.2.11.5.2: CONTROLLED A3 PHASE-AWARE CONTRADICTION ABLATION")
    print("=" * 90)

    # ── Phase 1: Environment & Preflight Checks ──────────────────────────────
    print("\n[PHASE 1: INTEGRITY PREFLIGHT]")
    git_commit = get_git_commit()
    print(f"  Current Git Commit:         {git_commit}")

    # Check Ollama status
    try:
        resp = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5)
        tag_data = json.loads(resp.read().decode())
        models = [m.get("name") for m in tag_data.get("models", [])]
        print(f"  Ollama Models:              {models}")
        assert any("qwen3:4b-instruct-2507-q4_K_M" in m for m in models), "Required Qwen model missing!"
    except Exception as e:
        print(f"  ERROR: Ollama daemon not reachable: {e}")
        return 1

    bench_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    sources_sha = hashlib.sha256(sources_path.read_bytes()).hexdigest()
    faiss_sha = hashlib.sha256(faiss_path.read_bytes()).hexdigest()
    chunks_sha = hashlib.sha256(chunks_path.read_bytes()).hexdigest()

    print(f"  Canonical Benchmark SHA:    {bench_sha}")
    print(f"  Sources CSV SHA:            {sources_sha}")
    print(f"  FAISS Index SHA:            {faiss_sha}")
    print(f"  Chunks JSON SHA:            {chunks_sha}")

    assert bench_sha == "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2"
    assert sources_sha == "355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34"
    assert faiss_sha == "d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0"
    assert chunks_sha == "0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd"

    # ── Phase 2: Arm A0 Execution (Control) ──────────────────────────────────
    print("\n[PHASE 2: EXECUTING ARM A0 (PHASE-AWARE ENABLED)]")
    config_a0 = EvaluationRunConfig(
        dataset_path=dataset_path,
        output_path=a0_result_path,
        split=SplitType.DEV,
        limit=100,
        batch_size=10,
        top_n_evidence=3,
        compact_schema=True,
        enable_exclusion_precedence=True,
        enable_temporal_retrieval_filtering=True,
        enable_scheme_isolation=True,
        enable_phase_aware_contradiction_handling=True,
        resume=True,
    )
    runner_a0 = EvaluationRunner(config=config_a0)
    fp_a0 = runner_a0.get_configuration_fingerprint()
    print(f"  A0 Fingerprint Hash:        {fp_a0.get('fingerprint_hash')}")
    assert fp_a0.get("fingerprint_hash") == "ecc66bcea2705ef7", f"Expected ecc66bcea2705ef7, got {fp_a0.get('fingerprint_hash')}"

    start_a0 = time.perf_counter()
    manifest_a0 = runner_a0.run_evaluation()
    elapsed_a0 = time.perf_counter() - start_a0
    print(f"  A0 Execution finished in:   {elapsed_a0:.2f}s ({elapsed_a0/60:.2f} min)")
    print(f"  A0 Total Executed:          {manifest_a0.total_cases_executed}")
    print(f"  A0 Successful:              {manifest_a0.successful_cases}")
    print(f"  A0 Failed:                  {manifest_a0.failed_cases}")
    a0_sha = hashlib.sha256(a0_result_path.read_bytes()).hexdigest()
    print(f"  A0 Result File SHA-256:     {a0_sha}")

    # ── Phase 3: Arm A3 Execution (Ablation) ─────────────────────────────────
    print("\n[PHASE 3: EXECUTING ARM A3 (PHASE-AWARE DISABLED)]")
    config_a3 = EvaluationRunConfig(
        dataset_path=dataset_path,
        output_path=a3_result_path,
        split=SplitType.DEV,
        limit=100,
        batch_size=10,
        top_n_evidence=3,
        compact_schema=True,
        enable_exclusion_precedence=True,
        enable_temporal_retrieval_filtering=True,
        enable_scheme_isolation=True,
        enable_phase_aware_contradiction_handling=False,
        resume=True,
    )
    runner_a3 = EvaluationRunner(config=config_a3)
    fp_a3 = runner_a3.get_configuration_fingerprint()
    print(f"  A3 Fingerprint Hash:        {fp_a3.get('fingerprint_hash')}")
    assert fp_a3.get("fingerprint_hash") == "35ddc025b81d3eb5", f"Expected 35ddc025b81d3eb5, got {fp_a3.get('fingerprint_hash')}"
    assert fp_a3.get("enable_phase_aware_contradiction_handling") is False

    start_a3 = time.perf_counter()
    manifest_a3 = runner_a3.run_evaluation()
    elapsed_a3 = time.perf_counter() - start_a3
    print(f"  A3 Execution finished in:   {elapsed_a3:.2f}s ({elapsed_a3/60:.2f} min)")
    print(f"  A3 Total Executed:          {manifest_a3.total_cases_executed}")
    print(f"  A3 Successful:              {manifest_a3.successful_cases}")
    print(f"  A3 Failed:                  {manifest_a3.failed_cases}")
    a3_sha = hashlib.sha256(a3_result_path.read_bytes()).hexdigest()
    print(f"  A3 Result File SHA-256:     {a3_sha}")

    # ── Phase 4: Analysis & Metrics ──────────────────────────────────────────
    print("\n[PHASE 4: METRICS & PAIRED ANALYSIS]")
    with open(a0_result_path, "r", encoding="utf-8") as f:
        a0_records = [json.loads(line) for line in f if line.strip()]
    with open(a3_result_path, "r", encoding="utf-8") as f:
        a3_records = [json.loads(line) for line in f if line.strip()]

    print(f"  A0 Records Loaded:          {len(a0_records)}")
    print(f"  A3 Records Loaded:          {len(a3_records)}")
    assert len(a0_records) == 100
    assert len(a3_records) == 100

    metrics_a0 = compute_metrics(a0_records)
    metrics_a3 = compute_metrics(a3_records)
    paired_analysis = compute_paired_contingency(a0_records, a3_records)
    phase_cohort_analysis = analyze_phase_cohort(a0_records, a3_records)

    print("\nPRIMARY METRICS COMPARISON:")
    print(f"  Metric                     Arm A0 (On)      Arm A3 (Off)     Delta")
    print(f"  Accuracy                   {metrics_a0['accuracy_completed']*100:.2f}%          {metrics_a3['accuracy_completed']*100:.2f}%          {paired_analysis['effect_size']['delta_pp']:+.2f} pp")
    print(f"  Balanced Accuracy          {metrics_a0['balanced_accuracy']*100:.2f}%          {metrics_a3['balanced_accuracy']*100:.2f}%          {(metrics_a3['balanced_accuracy']-metrics_a0['balanced_accuracy'])*100:+.2f} pp")
    print(f"  Macro F1 (Active)          {metrics_a0['macro_f1_active']:.4f}           {metrics_a3['macro_f1_active']:.4f}           {metrics_a3['macro_f1_active']-metrics_a0['macro_f1_active']:+.4f}")
    print(f"  Macro F1 (All 6)           {metrics_a0['macro_f1_all']:.4f}           {metrics_a3['macro_f1_all']:.4f}           {metrics_a3['macro_f1_all']-metrics_a0['macro_f1_all']:+.4f}")
    print(f"  Weighted F1                {metrics_a0['weighted_f1']:.4f}           {metrics_a3['weighted_f1']:.4f}           {metrics_a3['weighted_f1']-metrics_a0['weighted_f1']:+.4f}")
    print(f"  False Conflicts            {metrics_a0['false_conflicts']}                {metrics_a3['false_conflicts']}                {metrics_a3['false_conflicts']-metrics_a0['false_conflicts']:+d}")

    print("\nPAIRED CONTINGENCY TABLE:")
    tbl = paired_analysis["contingency_table"]
    print(f"  Both Correct (a):          {tbl['both_correct_a']}")
    print(f"  A0 Correct / A3 Wrong (b): {tbl['a0_correct_a3_wrong_b']} (Regressions)")
    print(f"  A0 Wrong / A3 Correct (c): {tbl['a0_wrong_a3_correct_c']} (Rescues)")
    print(f"  Both Wrong (d):            {tbl['both_wrong_d']}")
    print(f"  Total Discordant (b+c):    {tbl['discordant_pairs']}")
    mcn = paired_analysis["mcnemar"]
    print(f"  McNemar Chi2 (corrected):  {mcn['chi2_corrected']} (p = {mcn['p_value_chi2']:.6f})")
    print(f"  Exact Binomial p-value:    {mcn['exact_binomial_p']:.6f}")
    print(f"  Statistically Significant: {mcn['is_statistically_significant']}")
    print(f"  Newcombe 95% CI:           [{paired_analysis['effect_size']['ci_95_lower']:.2f}%, {paired_analysis['effect_size']['ci_95_upper']:.2f}%]")

    print("\nPHASE-SENSITIVE COHORT (N=25):")
    print(f"  A0 Correct:                {phase_cohort_analysis['a0_correct']} / 25 ({phase_cohort_analysis['a0_accuracy']*100:.1f}%)")
    print(f"  A3 Correct:                {phase_cohort_analysis['a3_correct']} / 25 ({phase_cohort_analysis['a3_accuracy']*100:.1f}%)")
    print(f"  Cohort Delta:              {phase_cohort_analysis['delta_pp']:+.2f} pp")

    # Save paired comparison JSON
    paired_data = {
        "step": "9.2.11.5.2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "a0_sha256": a0_sha,
        "a3_sha256": a3_sha,
        "a0_fingerprint": fp_a0.get("fingerprint_hash"),
        "a3_fingerprint": fp_a3.get("fingerprint_hash"),
        "metrics_a0": metrics_a0,
        "metrics_a3": metrics_a3,
        "paired_analysis": paired_analysis,
        "phase_cohort_analysis": phase_cohort_analysis,
    }
    # Save experiment manifest JSON
    manifest_data = {
        "step": "9.2.11.5.2",
        "experiment_name": "A3 Phase-Aware Policy Contradiction Handling Ablation",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "canonical_benchmark_sha256": bench_sha,
        "sources_csv_sha256": sources_sha,
        "faiss_index_sha256": faiss_sha,
        "chunks_json_sha256": chunks_sha,
        "arm_a0": {
            "name": "Arm A0 (Phase-Aware Enabled)",
            "result_file": str(a0_result_path.name),
            "sha256": a0_sha,
            "fingerprint": fp_a0.get("fingerprint_hash"),
            "execution_time_s": round(elapsed_a0, 2),
            "total_cases": len(a0_records),
            "accuracy": metrics_a0["accuracy_completed"],
            "macro_f1": metrics_a0["macro_f1_active"],
            "weighted_f1": metrics_a0["weighted_f1"],
        },
        "arm_a3": {
            "name": "Arm A3 (Phase-Aware Disabled)",
            "result_file": str(a3_result_path.name),
            "sha256": a3_sha,
            "fingerprint": fp_a3.get("fingerprint_hash"),
            "execution_time_s": round(elapsed_a3, 2),
            "total_cases": len(a3_records),
            "accuracy": metrics_a3["accuracy_completed"],
            "macro_f1": metrics_a3["macro_f1_active"],
            "weighted_f1": metrics_a3["weighted_f1"],
        },
        "delta": {
            "accuracy_pp": paired_analysis["effect_size"]["delta_pp"],
            "ci_95": [paired_analysis["effect_size"]["ci_95_lower"], paired_analysis["effect_size"]["ci_95_upper"]],
            "mcnemar_chi2": paired_analysis["mcnemar"]["chi2_corrected"],
            "mcnemar_p": paired_analysis["mcnemar"]["exact_binomial_p"],
            "is_significant": paired_analysis["mcnemar"]["is_statistically_significant"],
        },
    }

    # Convert any numpy/scipy booleans or numbers to native python types
    def clean_obj(obj):
        if isinstance(obj, dict):
            return {k: clean_obj(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [clean_obj(v) for v in obj]
        elif hasattr(obj, "item"):
            return obj.item()
        elif hasattr(obj, "__bool__") and not isinstance(obj, (int, float, str, list, dict)):
            return bool(obj)
        return obj

    paired_data = clean_obj(paired_data)
    manifest_data = clean_obj(manifest_data)

    with open(paired_comparison_path, "w", encoding="utf-8") as f:
        json.dump(paired_data, f, indent=2)
    print(f"\n  Saved paired comparison to: {paired_comparison_path}")

    with open(manifest_output_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"  Saved manifest to:          {manifest_output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

