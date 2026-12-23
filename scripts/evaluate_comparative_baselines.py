"""scripts/evaluate_comparative_baselines.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Authoritative metric reconstruction, statistical hypothesis testing, case-level error analysis,
and publication-ready visualization generation for Phase 10.3 comparative baselines.

Processes raw results from data/evaluation/results:
- B1: eval_dev_step_10_3_B1_logistic_regression.jsonl
- B2: eval_dev_step_10_3_B2_decision_tree.jsonl
- B3: eval_dev_step_10_3_B3_random_forest.jsonl
- B4: eval_dev_step_10_3_B4_linear_svm.jsonl
- B5: eval_dev_step_10_3_B5_standalone_qwen3.jsonl
- B6: eval_dev_step_10_3_B6_standard_rag.jsonl
- B7: eval_dev_step_10_3_B7_verity_ai.jsonl
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PROJECT_ROOT = Path("d:/Verity AI")
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.comparative_utils import (
    ACTIVE_CLASSES,
    LABEL_ORDER,
    benjamini_hochberg_correction,
    compute_comparative_metrics,
    compute_paired_mcnemar_comparison,
    holm_bonferroni_correction,
)

logger = logging.getLogger(__name__)

SYSTEM_FILES = {
    "B1": "data/evaluation/results/eval_dev_step_10_3_B1_logistic_regression.jsonl",
    "B2": "data/evaluation/results/eval_dev_step_10_3_B2_decision_tree.jsonl",
    "B3": "data/evaluation/results/eval_dev_step_10_3_B3_random_forest.jsonl",
    "B4": "data/evaluation/results/eval_dev_step_10_3_B4_linear_svm.jsonl",
    "B5": "data/evaluation/results/eval_dev_step_10_3_B5_standalone_qwen3.jsonl",
    "B6": "data/evaluation/results/eval_dev_step_10_3_B6_standard_rag.jsonl",
    "B7": "data/evaluation/results/eval_dev_step_10_3_B7_verity_ai.jsonl",
}

SYSTEM_NAMES = {
    "B1": "B1 Logistic Regression",
    "B2": "B2 Decision Tree",
    "B3": "B3 Random Forest",
    "B4": "B4 Linear SVM",
    "B5": "B5 Standalone Qwen3",
    "B6": "B6 Standard RAG",
    "B7": "B7 Verity AI (C4)",
}


def load_system_records(rel_path: str) -> List[Dict[str, Any]]:
    """Load JSONL records from file."""
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        raise FileNotFoundError(f"Result file not found: {p}")
    records = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def run_full_reconstruction() -> Dict[str, Any]:
    """Execute complete authoritative comparative metric reconstruction."""
    print("=" * 80)
    print("PHASE 10.3: AUTHORITATIVE COMPARATIVE METRIC RECONSTRUCTION")
    print("=" * 80)

    # 1. Load ground truth from DEV benchmark
    bench_p = PROJECT_ROOT / "data/evaluation/benchmark_dataset.jsonl"
    with open(bench_p, "r", encoding="utf-8") as f:
        dev_cases = [json.loads(line) for line in f if line.strip() and json.loads(line).get("split") == "DEV"]

    dev_case_map = {c["case_id"]: c for c in dev_cases}
    case_ids = [c["case_id"] for c in dev_cases]
    y_true = [c.get("expected_category") or c.get("gold_verdict") for c in dev_cases]
    schemes = [c.get("scheme", "UNKNOWN") for c in dev_cases]

    # 2. Load all 7 system records
    system_records = {}
    system_predictions = {}
    system_metrics = {}

    for sys_id, rel_path in SYSTEM_FILES.items():
        recs = load_system_records(rel_path)
        system_records[sys_id] = recs
        rec_map = {r["case_id"]: r for r in recs}
        
        preds = []
        for cid in case_ids:
            if cid in rec_map:
                pred = rec_map[cid].get("predicted_verdict") or rec_map[cid].get("predicted_category") or "EXECUTION_ERROR"
                preds.append(pred)
            else:
                preds.append("EXECUTION_ERROR")
        system_predictions[sys_id] = preds

        # Reconstruct metrics
        metrics = compute_comparative_metrics(y_true, preds, schemes=schemes)
        
        # Calculate execution failures
        failures = sum(1 for p in preds if p not in LABEL_ORDER)
        metrics["execution_failure_count"] = failures
        metrics["execution_failure_rate"] = failures / len(case_ids)

        # Calculate false SUPPORTED specifically on CONTRADICTED
        false_supp_on_cont = sum(1 for yt, yp in zip(y_true, preds) if yt == "CONTRADICTED" and yp == "SUPPORTED")
        metrics["false_supported_on_contradicted"] = false_supp_on_cont

        system_metrics[sys_id] = metrics
        print(f"[{sys_id}] {SYSTEM_NAMES[sys_id]}: Accuracy={metrics['accuracy']:.4f}, "
              f"Active F1={metrics['active_macro_f1']:.4f}, Fixed F1={metrics['fixed_6class_macro_f1']:.4f}, "
              f"False SUPPORTED={metrics['false_supported_count']}")

    # 3. Statistical Hypotheses Testing
    print("\n" + "=" * 80)
    print("STATISTICAL HYPOTHESES TESTING")
    print("=" * 80)

    # Primary P1: B7 vs B5
    p1_res = compute_paired_mcnemar_comparison(y_true, system_predictions["B5"], system_predictions["B7"])
    # Primary P2: B7 vs B6
    p2_res = compute_paired_mcnemar_comparison(y_true, system_predictions["B6"], system_predictions["B7"])
    # Secondary H3: B6 vs B5
    h3_res = compute_paired_mcnemar_comparison(y_true, system_predictions["B5"], system_predictions["B6"])

    # Best Group A classifier
    group_a_accs = {sid: system_metrics[sid]["accuracy"] for sid in ["B1", "B2", "B3", "B4"]}
    best_group_a_id = max(group_a_accs, key=group_a_accs.get)
    # Secondary H4: B7 vs Best Group A
    h4_res = compute_paired_mcnemar_comparison(y_true, system_predictions[best_group_a_id], system_predictions["B7"])

    secondary_p_vals = [h3_res["mcnemar_exact_two_sided_p"], h4_res["mcnemar_exact_two_sided_p"]]
    bh_corr = benjamini_hochberg_correction(secondary_p_vals, alpha=0.05)
    hb_corr = holm_bonferroni_correction(secondary_p_vals, alpha=0.05)

    statistical_summary = {
        "primary_hypotheses": {
            "P1_B7_vs_B5": {
                "comparison": "B7 Proposed Verity AI vs B5 Standalone Qwen3",
                "accuracy_B7": system_metrics["B7"]["accuracy"],
                "accuracy_B5": system_metrics["B5"]["accuracy"],
                "accuracy_diff_pp": (system_metrics["B7"]["accuracy"] - system_metrics["B5"]["accuracy"]) * 100.0,
                "both_correct_n11": p1_res["contingency_matrix"]["both_correct_n11"],
                "both_incorrect_n00": p1_res["contingency_matrix"]["both_wrong_n00"],
                "b7_only_correct_n10": p1_res["contingency_matrix"]["treatment_only_correct_n10"],
                "comparator_only_correct_n01": p1_res["contingency_matrix"]["control_only_correct_n01"],
                "total_discordant": p1_res["contingency_matrix"]["total_discordant"],
                "mcnemar_exact_two_sided_p": p1_res["mcnemar_exact_two_sided_p"],
                "newcombe_paired_95_ci": p1_res["newcombe_paired_95_ci"],
                "clopper_pearson_discordance_95_ci": p1_res["clopper_pearson_discordance_95_ci"],
                "is_significant_nominal_05": p1_res["mcnemar_exact_two_sided_p"] < 0.05,
            },
            "P2_B7_vs_B6": {
                "comparison": "B7 Proposed Verity AI vs B6 Standard RAG",
                "accuracy_B7": system_metrics["B7"]["accuracy"],
                "accuracy_B6": system_metrics["B6"]["accuracy"],
                "accuracy_diff_pp": (system_metrics["B7"]["accuracy"] - system_metrics["B6"]["accuracy"]) * 100.0,
                "both_correct_n11": p2_res["contingency_matrix"]["both_correct_n11"],
                "both_incorrect_n00": p2_res["contingency_matrix"]["both_wrong_n00"],
                "b7_only_correct_n10": p2_res["contingency_matrix"]["treatment_only_correct_n10"],
                "comparator_only_correct_n01": p2_res["contingency_matrix"]["control_only_correct_n01"],
                "total_discordant": p2_res["contingency_matrix"]["total_discordant"],
                "mcnemar_exact_two_sided_p": p2_res["mcnemar_exact_two_sided_p"],
                "newcombe_paired_95_ci": p2_res["newcombe_paired_95_ci"],
                "clopper_pearson_discordance_95_ci": p2_res["clopper_pearson_discordance_95_ci"],
                "is_significant_nominal_05": p2_res["mcnemar_exact_two_sided_p"] < 0.05,
            },
        },
        "secondary_hypotheses": {
            "H3_B6_vs_B5": {
                "comparison": "B6 Standard RAG vs B5 Standalone Qwen3",
                "accuracy_B6": system_metrics["B6"]["accuracy"],
                "accuracy_B5": system_metrics["B5"]["accuracy"],
                "accuracy_diff_pp": (system_metrics["B6"]["accuracy"] - system_metrics["B5"]["accuracy"]) * 100.0,
                "mcnemar_p_raw": h3_res["mcnemar_exact_two_sided_p"],
                "bh_adjusted_p": bh_corr[0][1],
                "bh_significant_05": bh_corr[0][2],
                "hb_adjusted_p": hb_corr[0][1],
            },
            "H4_B7_vs_Best_Traditional": {
                "comparison": f"B7 Proposed Verity AI vs Best Group A ({best_group_a_id} {SYSTEM_NAMES[best_group_a_id]})",
                "accuracy_B7": system_metrics["B7"]["accuracy"],
                "accuracy_best_group_a": system_metrics[best_group_a_id]["accuracy"],
                "accuracy_diff_pp": (system_metrics["B7"]["accuracy"] - system_metrics[best_group_a_id]["accuracy"]) * 100.0,
                "mcnemar_p_raw": h4_res["mcnemar_exact_two_sided_p"],
                "bh_adjusted_p": bh_corr[1][1],
                "bh_significant_05": bh_corr[1][2],
                "hb_adjusted_p": hb_corr[1][1],
                "qualification": "Tested on pooled out-of-fold predictions; subject to in-domain CV training dependence.",
            },
        },
    }

    print(f"P1 (B7 vs B5): Diff={statistical_summary['primary_hypotheses']['P1_B7_vs_B5']['accuracy_diff_pp']:+.2f} pp, p={p1_res['mcnemar_exact_two_sided_p']:.4e}")
    print(f"P2 (B7 vs B6): Diff={statistical_summary['primary_hypotheses']['P2_B7_vs_B6']['accuracy_diff_pp']:+.2f} pp, p={p2_res['mcnemar_exact_two_sided_p']:.4e}")

    # 4. Compare fresh B7 against historical A0
    print("\n" + "=" * 80)
    print("B7 HISTORICAL A0 CONTROL COMPARISON")
    print("=" * 80)
    hist_p = PROJECT_ROOT / "data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl"
    hist_recs = []
    with open(hist_p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                hist_recs.append(json.loads(line))
    hist_map = {r["case_id"]: r for r in hist_recs}
    hist_preds = [hist_map[cid]["predicted_category"] for cid in case_ids]
    
    b7_hist_agreement = sum(1 for p_b7, p_h in zip(system_predictions["B7"], hist_preds) if p_b7 == p_h)
    b7_hist_comp = {
        "fresh_b7_accuracy": system_metrics["B7"]["accuracy"],
        "historical_a0_accuracy": 0.61,
        "agreement_count": b7_hist_agreement,
        "agreement_rate": b7_hist_agreement / 100.0,
        "prediction_drift_count": 100 - b7_hist_agreement,
    }
    print(f"Fresh B7 vs Historical A0 Agreement: {b7_hist_agreement}/100 ({b7_hist_comp['agreement_rate']*100:.1f}%)")

    # 5. Case-Level Error Analysis & Matrix
    print("\n" + "=" * 80)
    print("CASE-LEVEL PREDICTION MATRIX & ERROR ANALYSIS")
    print("=" * 80)

    prediction_matrix_rows = []
    error_analysis_rows = []

    for idx, cid in enumerate(case_ids):
        gold = y_true[idx]
        scheme = schemes[idx]
        claim_text = dev_case_map[cid]["claim_text"]
        
        row = {
            "case_id": cid,
            "scheme": scheme,
            "gold_verdict": gold,
            "claim_text": claim_text,
        }
        for sid in SYSTEM_FILES.keys():
            row[f"{sid}_pred"] = system_predictions[sid][idx]
            row[f"{sid}_correct"] = (system_predictions[sid][idx] == gold)

        prediction_matrix_rows.append(row)

        # Categorize case dynamics
        b7_corr = (system_predictions["B7"][idx] == gold)
        b6_corr = (system_predictions["B6"][idx] == gold)
        b5_corr = (system_predictions["B5"][idx] == gold)
        all_corr = all(system_predictions[sid][idx] == gold for sid in SYSTEM_FILES.keys())
        none_corr = all(system_predictions[sid][idx] != gold for sid in SYSTEM_FILES.keys())

        dynamics = "STANDARD"
        if all_corr:
            dynamics = "ALL_CORRECT"
        elif none_corr:
            dynamics = "ALL_INCORRECT"
        elif b7_corr and not b6_corr and not b5_corr:
            dynamics = "B7_RESCUED_OVER_LLM_AND_RAG"
        elif b7_corr and not b6_corr:
            dynamics = "B7_RESCUED_OVER_RAG"
        elif not b7_corr and b6_corr:
            dynamics = "B7_REGRESSED_VS_RAG"
        elif not b7_corr and b5_corr:
            dynamics = "B7_REGRESSED_VS_LLM"

        # Check safety failure: false SUPPORTED on CONTRADICTED
        safety_violation = (gold == "CONTRADICTED" and system_predictions["B7"][idx] == "SUPPORTED")

        error_analysis_rows.append({
            "case_id": cid,
            "scheme": scheme,
            "gold_verdict": gold,
            "b7_pred": system_predictions["B7"][idx],
            "b6_pred": system_predictions["B6"][idx],
            "b5_pred": system_predictions["B5"][idx],
            "dynamics": dynamics,
            "b7_safety_violation": safety_violation,
            "claim_text": claim_text,
        })

    # Save Case-by-System CSV
    out_dir = PROJECT_ROOT / "research/reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "step_10_3_case_prediction_matrix.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(prediction_matrix_rows[0].keys()))
        writer.writeheader()
        writer.writerows(prediction_matrix_rows)

    with open(out_dir / "step_10_3_error_analysis.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(error_analysis_rows[0].keys()))
        writer.writeheader()
        writer.writerows(error_analysis_rows)

    # 6. Save Metrics CSV & JSON
    metrics_summary_table = []
    for sid in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]:
        m = system_metrics[sid]
        metrics_summary_table.append({
            "model_id": sid,
            "model_name": SYSTEM_NAMES[sid],
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"],
            "active_macro_f1": m["active_macro_f1"],
            "fixed_6class_macro_f1": m["fixed_6class_macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "supported_precision": m["supported_precision"],
            "contradicted_recall": m["contradicted_recall"],
            "false_supported_count": m["false_supported_count"],
            "false_supported_on_contradicted": m["false_supported_on_contradicted"],
            "false_conflicting_count": m["false_conflicting_count"],
            "execution_failure_count": m["execution_failure_count"],
        })

    with open(out_dir / "step_10_3_comparative_metrics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_summary_table[0].keys()))
        writer.writeheader()
        writer.writerows(metrics_summary_table)

    with open(out_dir / "step_10_3_authoritative_metrics.json", "w", encoding="utf-8") as f:
        json.dump(system_metrics, f, indent=2)

    with open(out_dir / "step_10_3_statistical_comparisons.json", "w", encoding="utf-8") as f:
        json.dump(statistical_summary, f, indent=2)

    with open(out_dir / "step_10_3_B7_historical_control_comparison.json", "w", encoding="utf-8") as f:
        json.dump(b7_hist_comp, f, indent=2)

    # Save Confusion Matrices CSV
    with open(out_dir / "step_10_3_confusion_matrices.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model_id", "model_name", "gold_class"] + LABEL_ORDER)
        for sid in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]:
            cm = system_metrics[sid]["confusion_matrix"]
            for i, gold_lbl in enumerate(LABEL_ORDER):
                writer.writerow([sid, SYSTEM_NAMES[sid], gold_lbl] + cm[i])

    # 7. Generate 10 Publication-Ready Figures
    print("\n" + "=" * 80)
    print("GENERATING PUBLICATION-READY FIGURES")
    print("=" * 80)
    fig_dir = PROJECT_ROOT / "research/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figure_manifest = []

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    colors = ["#4A90E2", "#50E3C2", "#F5A623", "#9013FE", "#E74C3C", "#34495E", "#27AE60"]

    # Figure 1: Seven-system accuracy comparison
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    models = [SYSTEM_NAMES[sid] for sid in SYSTEM_FILES.keys()]
    accs = [system_metrics[sid]["accuracy"] * 100.0 for sid in SYSTEM_FILES.keys()]
    bars = ax.bar(models, accs, color=colors, edgecolor="black", linewidth=0.8)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Canonical DEV Benchmark: Seven-System Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 100)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.xticks(rotation=25, ha="right", fontsize=10)
    plt.tight_layout()
    f1_path = fig_dir / "fig_10_3_01_accuracy_comparison.png"
    plt.savefig(f1_path)
    plt.close()
    figure_manifest.append({"id": "fig_01", "name": "Seven-System Accuracy Comparison", "path": str(f1_path)})

    # Figure 2: Active macro F1 comparison
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    act_f1s = [system_metrics[sid]["active_macro_f1"] for sid in SYSTEM_FILES.keys()]
    bars = ax.bar(models, act_f1s, color=colors, edgecolor="black", linewidth=0.8)
    ax.set_ylabel("Active 4-Class Macro F1", fontsize=12)
    ax.set_title("Canonical DEV Benchmark: Active Macro F1 Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.0)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.xticks(rotation=25, ha="right", fontsize=10)
    plt.tight_layout()
    f2_path = fig_dir / "fig_10_3_02_active_macro_f1.png"
    plt.savefig(f2_path)
    plt.close()
    figure_manifest.append({"id": "fig_02", "name": "Active Macro F1 Comparison", "path": str(f2_path)})

    # Figure 3: Fixed six-class macro F1 comparison
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    fix_f1s = [system_metrics[sid]["fixed_6class_macro_f1"] for sid in SYSTEM_FILES.keys()]
    bars = ax.bar(models, fix_f1s, color=colors, edgecolor="black", linewidth=0.8)
    ax.set_ylabel("Fixed 6-Class Macro F1", fontsize=12)
    ax.set_title("Canonical DEV Benchmark: Fixed Six-Class Macro F1 Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.0)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.xticks(rotation=25, ha="right", fontsize=10)
    plt.tight_layout()
    f3_path = fig_dir / "fig_10_3_03_fixed_macro_f1.png"
    plt.savefig(f3_path)
    plt.close()
    figure_manifest.append({"id": "fig_03", "name": "Fixed Six-Class Macro F1 Comparison", "path": str(f3_path)})

    # Figure 4: Weighted F1 comparison
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    wt_f1s = [system_metrics[sid]["weighted_f1"] for sid in SYSTEM_FILES.keys()]
    bars = ax.bar(models, wt_f1s, color=colors, edgecolor="black", linewidth=0.8)
    ax.set_ylabel("Weighted F1 Score", fontsize=12)
    ax.set_title("Canonical DEV Benchmark: Weighted F1 Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.0)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.xticks(rotation=25, ha="right", fontsize=10)
    plt.tight_layout()
    f4_path = fig_dir / "fig_10_3_04_weighted_f1.png"
    plt.savefig(f4_path)
    plt.close()
    figure_manifest.append({"id": "fig_04", "name": "Weighted F1 Score Comparison", "path": str(f4_path)})

    # Figure 5: Precision, recall and F1 grouped comparison
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    x = np.arange(len(models))
    width = 0.25
    precs = [system_metrics[sid]["macro_precision"] for sid in SYSTEM_FILES.keys()]
    recs = [system_metrics[sid]["macro_recall"] for sid in SYSTEM_FILES.keys()]
    f1s = [system_metrics[sid]["active_macro_f1"] for sid in SYSTEM_FILES.keys()]
    ax.bar(x - width, precs, width, label="Macro Precision", color="#2980B9")
    ax.bar(x, recs, width, label="Macro Recall", color="#E67E22")
    ax.bar(x + width, f1s, width, label="Active Macro F1", color="#27AE60")
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Precision, Recall, and F1 Grouped Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=True)
    plt.tight_layout()
    f5_path = fig_dir / "fig_10_3_05_prf_grouped.png"
    plt.savefig(f5_path)
    plt.close()
    figure_manifest.append({"id": "fig_05", "name": "Precision, Recall, and F1 Grouped Comparison", "path": str(f5_path)})

    # Figure 6: Six-class confusion matrices for all 7 systems
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), dpi=300)
    axes = axes.flatten()
    short_labels = ["SUP", "CON", "PAR", "INS", "CNF", "TEM"]
    for idx, sid in enumerate(SYSTEM_FILES.keys()):
        cm = np.array(system_metrics[sid]["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[idx],
                    xticklabels=short_labels, yticklabels=short_labels)
        axes[idx].set_title(f"{SYSTEM_NAMES[sid]} (Acc={system_metrics[sid]['accuracy']*100:.1f}%)", fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("True")
    axes[7].axis("off")
    plt.suptitle("Six-Class Confusion Matrices across Seven Comparative Systems", fontsize=16, fontweight="bold")
    plt.tight_layout()
    f6_path = fig_dir / "fig_10_3_06_confusion_matrices.png"
    plt.savefig(f6_path)
    plt.close()
    figure_manifest.append({"id": "fig_06", "name": "Six-Class Confusion Matrices", "path": str(f6_path)})

    # Figure 7: Scheme-wise performance heatmap
    all_schemes = sorted(list(system_metrics["B7"]["scheme_accuracy"].keys()))
    scheme_mat = np.zeros((len(SYSTEM_FILES), len(all_schemes)))
    for r_idx, sid in enumerate(SYSTEM_FILES.keys()):
        for c_idx, s in enumerate(all_schemes):
            scheme_mat[r_idx, c_idx] = system_metrics[sid]["scheme_accuracy"].get(s, 0.0) * 100.0

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    sns.heatmap(scheme_mat, annot=True, fmt=".1f", cmap="YlGnBu", cbar=True, ax=ax,
                xticklabels=all_schemes, yticklabels=models)
    ax.set_title("Scheme-Wise Verification Accuracy Heatmap (%)", fontsize=14, fontweight="bold")
    plt.xticks(rotation=20, ha="right", fontsize=10)
    plt.tight_layout()
    f7_path = fig_dir / "fig_10_3_07_scheme_accuracy_heatmap.png"
    plt.savefig(f7_path)
    plt.close()
    figure_manifest.append({"id": "fig_07", "name": "Scheme-Wise Accuracy Heatmap", "path": str(f7_path)})

    # Figure 8: Traditional model fold-level variability
    fold_p = PROJECT_ROOT / "research/reports/step_10_1_dev_fold_manifest.json"
    with open(fold_p, "r", encoding="utf-8") as f:
        fold_cfg = json.load(f)
    # Collect fold accuracies for B1..B4
    fold_accs = {sid: [] for sid in ["B1", "B2", "B3", "B4"]}
    for sid in ["B1", "B2", "B3", "B4"]:
        recs = system_records[sid]
        for f_id in fold_cfg["folds"].keys():
            f_recs = [r for r in recs if r.get("fold_id") == f_id]
            if f_recs:
                c = sum(1 for r in f_recs if r["predicted_verdict"] == r["gold_verdict"])
                fold_accs[sid].append(c / len(f_recs) * 100.0)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    data = [fold_accs[sid] for sid in ["B1", "B2", "B3", "B4"]]
    ax.boxplot(data, tick_labels=["B1 LogReg", "B2 DecisionTree", "B3 RandomForest", "B4 LinearSVM"], patch_artist=True,
               boxprops=dict(facecolor="#D6EAF8", color="#2980B9"),
               medianprops=dict(color="#C0392B", linewidth=2))
    ax.set_ylabel("Fold Accuracy (%)", fontsize=12)
    ax.set_title("Group A: 5-Fold Cross-Validation Accuracy Variability", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 100)
    plt.tight_layout()
    f8_path = fig_dir / "fig_10_3_08_traditional_fold_variability.png"
    plt.savefig(f8_path)
    plt.close()
    figure_manifest.append({"id": "fig_08", "name": "Traditional Model Fold-Level Variability", "path": str(f8_path)})

    # Figure 9: False SUPPORTED safety comparison
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    false_supps = [system_metrics[sid]["false_supported_count"] for sid in SYSTEM_FILES.keys()]
    bars = ax.bar(models, false_supps, color="#E74C3C", edgecolor="black", linewidth=0.8)
    ax.set_ylabel("False SUPPORTED Predictions (Lower is Safer)", fontsize=12)
    ax.set_title("Safety Comparison: False SUPPORTED Predictions on DEV", fontsize=14, fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.4, f"{int(h)}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.xticks(rotation=25, ha="right", fontsize=10)
    plt.tight_layout()
    f9_path = fig_dir / "fig_10_3_09_safety_false_supported.png"
    plt.savefig(f9_path)
    plt.close()
    figure_manifest.append({"id": "fig_09", "name": "False SUPPORTED Safety Comparison", "path": str(f9_path)})

    # Figure 10: Paired accuracy difference plot with Newcombe 95% CIs
    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
    comps = ["P1 (B7 vs B5)", "P2 (B7 vs B6)"]
    diffs = [
        statistical_summary["primary_hypotheses"]["P1_B7_vs_B5"]["accuracy_diff_pp"],
        statistical_summary["primary_hypotheses"]["P2_B7_vs_B6"]["accuracy_diff_pp"],
    ]
    ci_p1 = statistical_summary["primary_hypotheses"]["P1_B7_vs_B5"]["newcombe_paired_95_ci"]
    ci_p2 = statistical_summary["primary_hypotheses"]["P2_B7_vs_B6"]["newcombe_paired_95_ci"]
    
    y_err = [
        [diffs[0] - ci_p1[0] * 100.0, ci_p1[1] * 100.0 - diffs[0]],
        [diffs[1] - ci_p2[0] * 100.0, ci_p2[1] * 100.0 - diffs[1]],
    ]
    y_err_t = np.array(y_err).T

    ax.errorbar(comps, diffs, yerr=y_err_t, fmt="o", color="#27AE60", ecolor="#2C3E50", elinewidth=2, capsize=6, markersize=8)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_ylabel("Accuracy Difference (percentage points)", fontsize=12)
    ax.set_title("Primary Architectural Differences with Newcombe 95% CIs", fontsize=13, fontweight="bold")
    for idx, (c, d) in enumerate(zip(comps, diffs)):
        ax.text(idx + 0.05, d, f"{d:+.2f} pp", fontsize=10, fontweight="bold", va="center")
    plt.tight_layout()
    f10_path = fig_dir / "fig_10_3_10_paired_accuracy_differences.png"
    plt.savefig(f10_path)
    plt.close()
    figure_manifest.append({"id": "fig_10", "name": "Paired Accuracy Differences with Newcombe 95% CIs", "path": str(f10_path)})

    with open(out_dir / "step_10_3_figure_manifest.json", "w", encoding="utf-8") as f:
        json.dump(figure_manifest, f, indent=2)

    print("\n[SUCCESS] Authoritative metric reconstruction and visualizations complete.")
    return system_metrics


if __name__ == "__main__":
    run_full_reconstruction()

