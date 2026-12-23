"""
scripts/run_step_9_2_11_11_a4_1_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.11.11: A4.1 Controlled Dual-Cohort Runtime Scheme Alias Normalization Ablation.

Executes the four approved experimental arms across DEV benchmark datasets:
  - Arm 1: Cohort A (Canonical DEV) + A0 (enable_runtime_scheme_alias_normalization = True)
  - Arm 2: Cohort A (Canonical DEV) + A4.1 (enable_runtime_scheme_alias_normalization = False)
  - Arm 3: Cohort B (Acronym DEV) + A0 (enable_runtime_scheme_alias_normalization = True)
  - Arm 4: Cohort B (Acronym DEV) + A4.1 (enable_runtime_scheme_alias_normalization = False)

Outputs:
  - 4 Evaluation Result JSONL files in data/evaluation/results/
  - 4 Run Manifest JSON files in data/evaluation/results/
  - research/reports/step_9_2_11_11_A4_1_execution_manifest.json
  - research/reports/step_9_2_11_11_A4_1_case_transitions.csv
  - research/reports/step_9_2_11_11_A4_1_retrieval_comparison.json
  - docs/research/step_9_2_11_11_A4_1_dual_cohort_execution_report.md
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Force Ollama configuration
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"

from verity.config import get_settings
get_settings.cache_clear()

from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.retrieval.retriever import EvidenceRetriever, RetrievalQueryBuilder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("step_9_2_11_11_a4_1_eval")

CLASSES = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "CONFLICTING_EVIDENCE",
    "TEMPORALLY_UNDETERMINED",
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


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
        "Ayushman Bharat PM-JAY": {"total": 0, "correct": 0},
        "PM Awas Yojana Urban": {"total": 0, "correct": 0},
        "PM Ujjwala Yojana": {"total": 0, "correct": 0},
        "National Scholarship Portal - CSSS": {"total": 0, "correct": 0},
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

    accuracy = correct / total_completed if total_completed > 0 else 0.0

    per_class = {}
    active_classes = []
    class_recalls = []
    for c in CLASSES:
        tp = cm[c][c]
        pred_total = sum(cm[g][c] for g in CLASSES)
        gold_total = sum(cm[c][p] for p in CLASSES)

        prec = tp / pred_total if pred_total > 0 else 0.0
        rec = tp / gold_total if gold_total > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        if gold_total > 0:
            active_classes.append(c)
            class_recalls.append(rec)

        per_class[c] = {
            "true_positives": tp,
            "predicted_total": pred_total,
            "gold_total": gold_total,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    balanced_acc = sum(class_recalls) / len(class_recalls) if class_recalls else 0.0
    macro_f1_active = (
        sum(per_class[c]["f1"] for c in active_classes) / len(active_classes) if active_classes else 0.0
    )
    macro_prec_active = (
        sum(per_class[c]["precision"] for c in active_classes) / len(active_classes) if active_classes else 0.0
    )
    macro_rec_active = (
        sum(per_class[c]["recall"] for c in active_classes) / len(active_classes) if active_classes else 0.0
    )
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
        if data["total"] > 0:
            scheme_metrics[s] = {
                "total": data["total"],
                "correct": data["correct"],
                "accuracy": round(data["correct"] / data["total"], 4),
            }

    mean_lat = float(np.mean(processing_times)) if processing_times else 0.0
    median_lat = float(np.median(processing_times)) if processing_times else 0.0

    return {
        "total_completed": total_completed,
        "correct": correct,
        "accuracy": round(accuracy, 4),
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


def compute_paired_comparison(records_enabled: list[dict], records_disabled: list[dict]) -> dict:
    e_by_id = {r["case_id"]: r for r in records_enabled}
    d_by_id = {r["case_id"]: r for r in records_disabled}

    a = 0  # Both correct
    b = 0  # Enabled correct, Disabled incorrect (Regression when disabled)
    c = 0  # Enabled incorrect, Disabled correct (Rescue when disabled)
    d = 0  # Both incorrect

    transitions = []
    matrix = {g: {p: 0 for p in CLASSES} for g in CLASSES}

    for cid, r_e in e_by_id.items():
        r_d = d_by_id[cid]
        gold = r_e["expected_category"]
        p_e = r_e["predicted_category"]
        p_d = r_d["predicted_category"]

        corr_e = (p_e == gold)
        corr_d = (p_d == gold)

        matrix[p_e][p_d] += 1

        if corr_e and corr_d:
            a += 1
            t_type = "BOTH_CORRECT"
        elif corr_e and not corr_d:
            b += 1
            t_type = "ENABLED_CORRECT_DISABLED_WRONG"
        elif not corr_e and corr_d:
            c += 1
            t_type = "ENABLED_WRONG_DISABLED_CORRECT"
        else:
            d += 1
            t_type = "BOTH_WRONG_SAME" if p_e == p_d else "BOTH_WRONG_DIFFERENT"

        evidence_diff = (r_e.get("retrieved_evidence_ids") != r_d.get("retrieved_evidence_ids"))

        transitions.append({
            "case_id": cid,
            "scheme": r_e.get("scheme"),
            "retrieval_scheme": r_e.get("retrieval_scheme") or r_d.get("retrieval_scheme"),
            "expected_category": gold,
            "enabled_prediction": p_e,
            "disabled_prediction": p_d,
            "enabled_correct": corr_e,
            "disabled_correct": corr_d,
            "transition_type": t_type,
            "evidence_differs": evidence_diff,
            "enabled_evidence_ids": r_e.get("retrieved_evidence_ids", []),
            "disabled_evidence_ids": r_d.get("retrieved_evidence_ids", []),
        })

    n_discordant = b + c
    if n_discordant > 0:
        binom_res = stats.binomtest(k=b, n=n_discordant, p=0.5, alternative="two-sided")
        exact_p = binom_res.pvalue
        mcnemar_chi2 = ((abs(b - c) - 1.0) ** 2) / n_discordant
        mcnemar_p_chi2 = 1.0 - stats.chi2.cdf(mcnemar_chi2, df=1)
    else:
        exact_p = 1.0
        mcnemar_chi2 = 0.0
        mcnemar_p_chi2 = 1.0

    n = len(records_enabled)
    p_e = (a + b) / n
    p_d = (a + c) / n
    delta_pp = (p_d - p_e) * 100.0  # disabled - enabled

    # Newcombe paired CI for difference in proportions
    z = 1.959963984540054
    l1 = (2 * n * p_e + z * z - z * math.sqrt(z * z + 4 * n * p_e * (1 - p_e))) / (2 * (n + z * z))
    u1 = (2 * n * p_e + z * z + z * math.sqrt(z * z + 4 * n * p_e * (1 - p_e))) / (2 * (n + z * z))
    l2 = (2 * n * p_d + z * z - z * math.sqrt(z * z + 4 * n * p_d * (1 - p_d))) / (2 * (n + z * z))
    u2 = (2 * n * p_d + z * z + z * math.sqrt(z * z + 4 * n * p_d * (1 - p_d))) / (2 * (n + z * z))

    denom = math.sqrt(p_e * (1 - p_e) * p_d * (1 - p_d)) if p_e * (1 - p_e) * p_d * (1 - p_d) > 0 else 1.0
    phi = (a * d - b * c) / (n * n * denom)
    phi = max(-1.0, min(1.0, phi))

    ci_lower = (p_d - p_e) - math.sqrt((p_d - l2) ** 2 + (u1 - p_e) ** 2 - 2 * phi * (p_d - l2) * (u1 - p_e))
    ci_upper = (p_d - p_e) + math.sqrt((u2 - p_d) ** 2 + (p_e - l1) ** 2 - 2 * phi * (u2 - p_d) * (p_e - l1))

    return {
        "contingency_table": {
            "both_correct_a": a,
            "enabled_correct_disabled_wrong_b": b,
            "enabled_wrong_disabled_correct_c": c,
            "both_wrong_d": d,
            "total_cases": n,
            "discordant_pairs": n_discordant,
        },
        "accuracy_enabled": round(p_e * 100.0, 2),
        "accuracy_disabled": round(p_d * 100.0, 2),
        "delta_pp": round(delta_pp, 2),
        "mcnemar_exact_p": exact_p,
        "mcnemar_chi2": round(mcnemar_chi2, 4),
        "mcnemar_chi2_p": round(mcnemar_p_chi2, 6),
        "paired_95_ci_lower_pp": round(ci_lower * 100.0, 2),
        "paired_95_ci_upper_pp": round(ci_upper * 100.0, 2),
        "transition_matrix": matrix,
        "transitions": transitions,
    }


def compute_interaction_analysis(
    records_arm1: list[dict],
    records_arm2: list[dict],
    records_arm3: list[dict],
    records_arm4: list[dict],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Computes interaction:
    Alias benefit under acronym: diff_B = (Arm 3 - Arm 4)
    Alias benefit under canonical: diff_A = (Arm 1 - Arm 2)
    Interaction = diff_B - diff_A
    Uses case-level bootstrap resampling preserving all four outcomes per claim.
    """
    by_id_1 = {r["case_id"]: (r["predicted_category"] == r["expected_category"]) for r in records_arm1}
    by_id_2 = {r["case_id"]: (r["predicted_category"] == r["expected_category"]) for r in records_arm2}
    by_id_3 = {r["case_id"]: (r["predicted_category"] == r["expected_category"]) for r in records_arm3}
    by_id_4 = {r["case_id"]: (r["predicted_category"] == r["expected_category"]) for r in records_arm4}

    case_ids = sorted(list(by_id_1.keys()))
    n = len(case_ids)

    corr_1 = np.array([by_id_1[cid] for cid in case_ids], dtype=float)
    corr_2 = np.array([by_id_2[cid] for cid in case_ids], dtype=float)
    corr_3 = np.array([by_id_3[cid] for cid in case_ids], dtype=float)
    corr_4 = np.array([by_id_4[cid] for cid in case_ids], dtype=float)

    # Point estimates
    benefit_canonical = (np.mean(corr_1) - np.mean(corr_2)) * 100.0
    benefit_acronym = (np.mean(corr_3) - np.mean(corr_4)) * 100.0
    interaction_point = benefit_acronym - benefit_canonical

    rng = np.random.default_rng(seed)
    boot_diffs = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        b_canon = (np.mean(corr_1[idx]) - np.mean(corr_2[idx])) * 100.0
        b_acro = (np.mean(corr_3[idx]) - np.mean(corr_4[idx])) * 100.0
        boot_diffs.append(b_acro - b_canon)

    boot_diffs = np.array(boot_diffs)
    ci_lower = float(np.percentile(boot_diffs, 2.5))
    ci_upper = float(np.percentile(boot_diffs, 97.5))

    return {
        "alias_benefit_canonical_pp": round(benefit_canonical, 2),
        "alias_benefit_acronym_pp": round(benefit_acronym, 2),
        "interaction_pp": round(interaction_point, 2),
        "bootstrap_95_ci_lower_pp": round(ci_lower, 2),
        "bootstrap_95_ci_upper_pp": round(ci_upper, 2),
        "bootstrap_replications": n_boot,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 9.2.11.11 A4.1 Evaluation Runner")
    parser.add_argument("--arm", choices=["1", "2", "3", "4", "all", "analyze"], default="all",
                        help="Specify arm to execute (1, 2, 3, 4, all, or analyze)")
    args = parser.parse_args()

    start_all = time.perf_counter()
    logger.info(f"Starting Step 9.2.11.11: A4.1 Controlled Dual-Cohort Experiment Execution (mode={args.arm})")

    dataset_canon = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    dataset_cohort_b = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset_cohort_b_acronym.jsonl"
    sources_path = PROJECT_ROOT / "data" / "sources.csv"
    faiss_path = PROJECT_ROOT / "data" / "vector_store" / "faiss.index"
    chunks_path = PROJECT_ROOT / "data" / "vector_store" / "chunks.json"

    # Preflight Checksums
    logger.info("Preflight artifact checksum verification...")
    assert sha256_file(dataset_canon) == "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2"
    assert sha256_file(dataset_cohort_b) == "a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb"
    assert sha256_file(sources_path) == "355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34"
    assert sha256_file(faiss_path) == "d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0"
    assert sha256_file(chunks_path) == "0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd"
    logger.info("All 5 static reference artifacts verified byte-identical.")

    arm_definitions = [
        {
            "id": "Arm 1",
            "name": "Canonical A0 enabled",
            "dataset": dataset_canon,
            "enable_alias": True,
            "expected_fp": "ecc66bcea2705ef7",
            "out_file": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_11_11_A4_1_canonical_enabled.jsonl",
        },
        {
            "id": "Arm 2",
            "name": "Canonical A4.1 disabled",
            "dataset": dataset_canon,
            "enable_alias": False,
            "expected_fp": "053073ef45d04887",
            "out_file": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_11_11_A4_1_canonical_disabled.jsonl",
        },
        {
            "id": "Arm 3",
            "name": "Acronym A0 enabled",
            "dataset": dataset_cohort_b,
            "enable_alias": True,
            "expected_fp": "0e94c97e97cf7f8e",
            "out_file": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_11_11_A4_1_acronym_enabled.jsonl",
        },
        {
            "id": "Arm 4",
            "name": "Acronym A4.1 disabled",
            "dataset": dataset_cohort_b,
            "enable_alias": False,
            "expected_fp": "24042fc8db69e456",
            "out_file": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_11_11_A4_1_acronym_disabled.jsonl",
        },
    ]

    arms_to_run = []
    if args.arm == "all":
        arms_to_run = arm_definitions
    elif args.arm in ("1", "2", "3", "4"):
        target_id = f"Arm {args.arm}"
        arms_to_run = [a for a in arm_definitions if a["id"] == target_id]
    elif args.arm == "analyze":
        arms_to_run = []

    for arm in arms_to_run:
        arm_id = arm["id"]
        arm_name = arm["name"]
        out_path = arm["out_file"]
        dpath = arm["dataset"]
        flag = arm["enable_alias"]
        expected_fp = arm["expected_fp"]

        logger.info(f"--- Preparing {arm_id}: {arm_name} ---")

        cfg = EvaluationRunConfig(
            dataset_path=dpath,
            output_path=out_path,
            split=SplitType.DEV,
            limit=100,
            batch_size=10,
            top_n_evidence=3,
            compact_schema=True,
            enable_exclusion_precedence=True,
            enable_temporal_retrieval_filtering=True,
            enable_scheme_isolation=True,
            enable_phase_aware_contradiction_handling=True,
            enable_runtime_scheme_alias_normalization=flag,
            resume=True,
        )

        runner = EvaluationRunner(config=cfg)
        fp = runner.get_configuration_fingerprint()
        actual_fp = fp["fingerprint_hash"]
        logger.info(f"Fingerprint: {actual_fp} (expected: {expected_fp})")
        assert actual_fp == expected_fp, f"Fingerprint mismatch on {arm_id}! Expected {expected_fp}, got {actual_fp}"

        logger.info(f"Executing inference for {arm_id} ({arm_name})...")
        t0 = time.perf_counter()
        manifest = runner.run_evaluation()
        t1 = time.perf_counter()
        elapsed = t1 - t0
        logger.info(f"{arm_id} finished in {elapsed:.2f}s ({elapsed/60:.2f} min). Executed: {manifest.total_cases_executed}, Success: {manifest.successful_cases}, Failed: {manifest.failed_cases}")

        assert manifest.total_cases_executed == 100, f"Expected 100 cases, got {manifest.total_cases_executed}"
        assert manifest.successful_cases == 100, f"Expected 100 successes, got {manifest.successful_cases}"

        out_sha = sha256_file(out_path)
        logger.info(f"{arm_id} result SHA-256: {out_sha}")

    if args.arm != "all" and args.arm != "analyze":
        logger.info(f"Arm {args.arm} completed successfully. Run remaining arms or run with --arm analyze when all arms complete.")
        return 0

    # Ensure all 4 result files exist before running analysis
    for arm in arm_definitions:
        if not arm["out_file"].exists():
            logger.error(f"Cannot run analysis: output file {arm['out_file']} does not exist!")
            return 1

    arm_manifests = {}
    arm_records = {}
    for arm in arm_definitions:
        arm_id = arm["id"]
        out_path = arm["out_file"]
        dpath = arm["dataset"]
        flag = arm["enable_alias"]
        expected_fp = arm["expected_fp"]

        records = []
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        assert len(records) == 100, f"{arm_id} has {len(records)} records, expected 100"

        # Read manifest if exists
        man_path = out_path.parent / f"{out_path.stem}.manifest.json"
        elapsed = 0.0
        if man_path.exists():
            m_data = json.loads(man_path.read_text(encoding="utf-8"))
            elapsed = m_data.get("duration_seconds") or 0.0

        arm_manifests[arm_id] = {
            "id": arm_id,
            "name": arm["name"],
            "dataset_path": str(dpath.relative_to(PROJECT_ROOT)),
            "dataset_sha256": sha256_file(dpath),
            "enable_runtime_scheme_alias_normalization": flag,
            "fingerprint_hash": expected_fp,
            "output_path": str(out_path.relative_to(PROJECT_ROOT)),
            "output_sha256": sha256_file(out_path),
            "elapsed_seconds": round(elapsed, 2),
            "total_cases_executed": len(records),
            "successful_cases": len(records),
            "failed_cases": 0,
            "manifest_file": str(man_path.relative_to(PROJECT_ROOT)) if man_path.exists() else None,
        }
        arm_records[arm_id] = records

    # Metrics calculation
    logger.info("Computing metrics across all 4 arms...")
    arm_metrics = {}
    for arm_id, records in arm_records.items():
        arm_metrics[arm_id] = compute_metrics(records)

    # Paired comparisons
    logger.info("Computing primary comparisons (A & B) and secondary comparisons (C & D)...")
    comp_a = compute_paired_comparison(arm_records["Arm 1"], arm_records["Arm 2"])
    comp_b = compute_paired_comparison(arm_records["Arm 3"], arm_records["Arm 4"])
    comp_c = compute_paired_comparison(arm_records["Arm 1"], arm_records["Arm 3"])
    comp_d = compute_paired_comparison(arm_records["Arm 2"], arm_records["Arm 4"])

    # Interaction analysis
    logger.info("Computing interaction effect via case-level bootstrap...")
    interaction_res = compute_interaction_analysis(
        arm_records["Arm 1"],
        arm_records["Arm 2"],
        arm_records["Arm 3"],
        arm_records["Arm 4"],
        n_boot=10000,
        seed=42,
    )

    # Retrieval-level diagnostics
    logger.info("Reconstructing retrieval-level diagnostics...")
    retriever_alias_on = EvidenceRetriever(enable_runtime_scheme_alias_normalization=True)
    retriever_alias_off = EvidenceRetriever(enable_runtime_scheme_alias_normalization=False)
    query_builder = RetrievalQueryBuilder()

    retrieval_comparison = []
    empty_primary_count = {"Arm 1": 0, "Arm 2": 0, "Arm 3": 0, "Arm 4": 0}
    evidence_diff_count = {"Comp_A": 0, "Comp_B": 0, "Comp_C": 0, "Comp_D": 0}

    for idx in range(100):
        r1 = arm_records["Arm 1"][idx]
        r2 = arm_records["Arm 2"][idx]
        r3 = arm_records["Arm 3"][idx]
        r4 = arm_records["Arm 4"][idx]

        cid = r1["case_id"]
        scheme_canon = r1["scheme"]
        scheme_acro = r3["retrieval_scheme"]
        claim_text = r1["input_claim"]

        e1 = r1.get("retrieved_evidence_ids", [])
        e2 = r2.get("retrieved_evidence_ids", [])
        e3 = r3.get("retrieved_evidence_ids", [])
        e4 = r4.get("retrieved_evidence_ids", [])

        if e1 != e2:
            evidence_diff_count["Comp_A"] += 1
        if e3 != e4:
            evidence_diff_count["Comp_B"] += 1
        if e1 != e3:
            evidence_diff_count["Comp_C"] += 1
        if e2 != e4:
            evidence_diff_count["Comp_D"] += 1

        retrieval_comparison.append({
            "case_id": cid,
            "canonical_scheme": scheme_canon,
            "acronym_scheme": scheme_acro,
            "evidence_arm1": e1,
            "evidence_arm2": e2,
            "evidence_arm3": e3,
            "evidence_arm4": e4,
            "evidence_diff_A": (e1 != e2),
            "evidence_diff_B": (e3 != e4),
            "pred_arm1": r1["predicted_category"],
            "pred_arm2": r2["predicted_category"],
            "pred_arm3": r3["predicted_category"],
            "pred_arm4": r4["predicted_category"],
            "expected_category": r1["expected_category"],
        })

    # Historical A0 comparison
    logger.info("Reconciling fresh Arm 1 with historical canonical A0...")
    hist_a0_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl"
    hist_records = []
    with open(hist_a0_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                hist_records.append(json.loads(line))
    hist_metrics = compute_metrics(hist_records)
    hist_comp = compute_paired_comparison(hist_records, arm_records["Arm 1"])

    # Write Case Transitions CSV
    csv_path = PROJECT_ROOT / "research" / "reports" / "step_9_2_11_11_A4_1_case_transitions.csv"
    logger.info(f"Writing case transitions CSV to {csv_path}...")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "case_id",
            "canonical_scheme",
            "retrieval_scheme_acronym",
            "expected_category",
            "arm1_canon_enabled_pred",
            "arm2_canon_disabled_pred",
            "arm3_acro_enabled_pred",
            "arm4_acro_disabled_pred",
            "comp_a_transition",
            "comp_b_transition",
            "comp_a_evidence_diff",
            "comp_b_evidence_diff",
        ])
        for idx in range(100):
            t_a = comp_a["transitions"][idx]
            t_b = comp_b["transitions"][idx]
            writer.writerow([
                t_a["case_id"],
                t_a["scheme"],
                t_b["retrieval_scheme"],
                t_a["expected_category"],
                t_a["enabled_prediction"],
                t_a["disabled_prediction"],
                t_b["enabled_prediction"],
                t_b["disabled_prediction"],
                t_a["transition_type"],
                t_b["transition_type"],
                t_a["evidence_differs"],
                t_b["evidence_differs"],
            ])

    # Write Retrieval Comparison JSON
    retrieval_json_path = PROJECT_ROOT / "research" / "reports" / "step_9_2_11_11_A4_1_retrieval_comparison.json"
    logger.info(f"Writing retrieval comparison JSON to {retrieval_json_path}...")
    with open(retrieval_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "evidence_difference_summary": evidence_diff_count,
            "cases": retrieval_comparison,
        }, f, indent=2)

    # Write Execution Manifest JSON
    manifest_json_path = PROJECT_ROOT / "research" / "reports" / "step_9_2_11_11_A4_1_execution_manifest.json"
    logger.info(f"Writing execution manifest JSON to {manifest_json_path}...")
    with open(manifest_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "step": "9.2.11.11",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_git_commit(),
            "status": "EXECUTION_COMPLETE",
            "arms": arm_manifests,
            "metrics": {arm_id: {k: v for k, v in m.items() if k != "confusion_matrix"} for arm_id, m in arm_metrics.items()},
            "primary_comparisons": {
                "comparison_a_canonical": {k: v for k, v in comp_a.items() if k not in ("transition_matrix", "transitions")},
                "comparison_b_acronym": {k: v for k, v in comp_b.items() if k not in ("transition_matrix", "transitions")},
            },
            "secondary_comparisons": {
                "comparison_c_enabled_cross_cohort": {k: v for k, v in comp_c.items() if k not in ("transition_matrix", "transitions")},
                "comparison_d_disabled_cross_cohort": {k: v for k, v in comp_d.items() if k not in ("transition_matrix", "transitions")},
                "interaction_analysis": interaction_res,
            },
            "historical_a0_reconciliation": {
                "historical_metrics": {k: v for k, v in hist_metrics.items() if k != "confusion_matrix"},
                "comparison_with_fresh_arm1": {k: v for k, v in hist_comp.items() if k not in ("transition_matrix", "transitions")},
            },
        }, f, indent=2)

    total_time = time.perf_counter() - start_all
    logger.info(f"Experiment execution and data synthesis complete in {total_time:.2f}s ({total_time/60:.2f} min).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
