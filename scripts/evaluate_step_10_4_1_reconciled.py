"""scripts/evaluate_step_10_4_1_reconciled.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.4.1 Reconciled Seven-System Comparative Metric Reconstruction,
Statistical Hypothesis Testing, and Figure Generation.

Reconstructs authoritative comparative metrics across all 7 systems:
- Preserves 6 verified Phase 10.3 systems (B1, B2, B3, B4, B5, B7).
- Ingests corrected B6 Standard RAG results (eval_dev_step_10_4_1_B6_standard_rag_corrected.jsonl).
- Reconciles active vs fixed macro precision and recall metric definitions.
- Computes exact McNemar contingency tables and Newcombe paired 95% CIs.
- Recomputes Benjamini-Hochberg and Holm-Bonferroni corrections for secondary hypotheses.
- Outputs authoritative JSON/CSV reports and regenerates publication-ready figures.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path("d:/Verity AI")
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
    "B6": "data/evaluation/results/eval_dev_step_10_4_1_B6_standard_rag_corrected.jsonl",
    "B7": "data/evaluation/results/eval_dev_step_10_3_B7_verity_ai.jsonl",
}

SYSTEM_NAMES = {
    "B1": "TF-IDF + Logistic Regression",
    "B2": "TF-IDF + Decision Tree",
    "B3": "TF-IDF + Random Forest",
    "B4": "TF-IDF + Linear SVM",
    "B5": "Standalone Qwen3-4B",
    "B6": "Standard Dense RAG (Corrected)",
    "B7": "Proposed Verity AI (C4 Profile)",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def run_full_reconstruction():
    print("================================================================================")
    print("PHASE 10.4.1: RECONCILED SEVEN-SYSTEM METRIC RECONSTRUCTION")
    print("================================================================================")

    # 1. Load ground truth
    bench_p = PROJECT_ROOT / "data/evaluation/benchmark_dataset.jsonl"
    canonical_cases: Dict[str, Dict[str, Any]] = {}
    with open(bench_p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if item.get("split") == "DEV":
                    canonical_cases[item["case_id"]] = item

    assert len(canonical_cases) == 100, f"Expected 100 DEV cases, got {len(canonical_cases)}"
    canonical_case_ids = list(canonical_cases.keys())
    golds = [canonical_cases[cid]["expected_category"] for cid in canonical_case_ids]

    # 2. Ingest raw predictions for all 7 systems
    system_records: Dict[str, List[Dict[str, Any]]] = {}
    aligned_preds: Dict[str, List[str]] = {}

    for sid, rel_path in SYSTEM_FILES.items():
        p = PROJECT_ROOT / rel_path
        if not p.exists():
            raise FileNotFoundError(f"Missing raw result file for {sid}: {p}")
        recs: List[Dict[str, Any]] = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    recs.append(json.loads(line))
        assert len(recs) == 100, f"{sid}: expected 100 records, got {len(recs)}"
        system_records[sid] = recs

        # Align predictions to canonical_case_ids
        rec_map = {r["case_id"]: r for r in recs}
        preds = [
            rec_map[cid].get("predicted_verdict") or rec_map[cid].get("predicted_category") or "EXECUTION_ERROR"
            for cid in canonical_case_ids
        ]
        aligned_preds[sid] = preds
        print(f"Loaded {sid} ({SYSTEM_NAMES[sid]}): 100 records aligned.")

    # 3. Verify B6 retrieval integrity
    b6_recs = system_records["B6"]
    empty_b6 = [r for r in b6_recs if len(r.get("retrieved_evidence_ids", [])) == 0]
    assert len(empty_b6) == 0, f"FATAL: {len(empty_b6)} corrected B6 records still have empty retrieval!"
    print(f"[VERIFIED] Corrected B6 retrieval integrity: 100/100 claims have non-empty retrieved evidence.")

    # 4. Recompute metrics for all 7 systems
    system_metrics: Dict[str, Dict[str, Any]] = {}
    schemes = [canonical_cases[cid]["scheme"] for cid in canonical_case_ids]

    for sid in SYSTEM_FILES.keys():
        preds = aligned_preds[sid]
        m = compute_comparative_metrics(golds, preds, schemes=schemes)
        m["false_supported_on_contradicted"] = int(m["confusion_matrix"][1][0])
        m["execution_failure_count"] = sum(
            1 for cid in canonical_case_ids if system_records[sid][0].get("case_id") and
            next(r for r in system_records[sid] if r["case_id"] == cid).get("execution_status") not in ("SUCCESS", "SUCCESS_REGEX_RESCUE", None)
        )
        system_metrics[sid] = m
        print(
            f"[{sid}] Acc={m['accuracy']*100:.2f}%, BalAcc={m['balanced_accuracy']*100:.2f}%, "
            f"ActP={m['active_macro_precision']:.4f}, ActR={m['active_macro_recall']:.4f}, "
            f"ActF1={m['active_macro_f1']:.4f}, FixF1={m['fixed_6class_macro_f1']:.4f}, "
            f"FalseSUP={m['false_supported_count']} (on CON={m['false_supported_on_contradicted']})"
        )

    # 5. Statistical Hypothesis Testing
    print("\n[STATISTICAL HYPOTHESES RECONCILIATION]")
    b4_preds = aligned_preds["B4"]
    b5_preds = aligned_preds["B5"]
    b6_preds = aligned_preds["B6"]
    b7_preds = aligned_preds["B7"]

    p1_res = compute_paired_mcnemar_comparison(golds, y_pred_control=b5_preds, y_pred_treatment=b7_preds)
    p2_res = compute_paired_mcnemar_comparison(golds, y_pred_control=b6_preds, y_pred_treatment=b7_preds)
    h3_res = compute_paired_mcnemar_comparison(golds, y_pred_control=b5_preds, y_pred_treatment=b6_preds)
    h4_res = compute_paired_mcnemar_comparison(golds, y_pred_control=b4_preds, y_pred_treatment=b7_preds)

    # Secondary hypothesis testing corrections
    sec_p = [h3_res["mcnemar_exact_two_sided_p"], h4_res["mcnemar_exact_two_sided_p"]]
    bh_res = benjamini_hochberg_correction(sec_p, alpha=0.05)
    hb_res = holm_bonferroni_correction(sec_p, alpha=0.05)
    bh_p = [r[1] for r in bh_res]
    hb_p = [r[1] for r in hb_res]

    stat_summary = {
        "primary_hypotheses": {
            "P1_B7_vs_B5": {
                "comparison": "B7 Proposed Verity AI vs B5 Standalone Qwen3",
                "accuracy_B7": system_metrics["B7"]["accuracy"],
                "accuracy_B5": system_metrics["B5"]["accuracy"],
                "accuracy_diff_pp": round((system_metrics["B7"]["accuracy"] - system_metrics["B5"]["accuracy"]) * 100.0, 2),
                "both_correct_n11": p1_res["contingency_matrix"]["both_correct_n11"],
                "both_incorrect_n00": p1_res["contingency_matrix"]["both_wrong_n00"],
                "b7_only_correct_n10": p1_res["contingency_matrix"]["treatment_only_correct_n10"],
                "comparator_only_correct_n01": p1_res["contingency_matrix"]["control_only_correct_n01"],
                "total_discordant": p1_res["contingency_matrix"]["total_discordant"],
                "mcnemar_exact_two_sided_p": p1_res["mcnemar_exact_two_sided_p"],
                "newcombe_paired_95_ci": p1_res["newcombe_paired_95_ci"],
                "is_significant_nominal_05": p1_res["mcnemar_exact_two_sided_p"] < 0.05,
            },
            "P2_B7_vs_B6": {
                "comparison": "B7 Proposed Verity AI vs B6 Standard Dense RAG (Corrected)",
                "accuracy_B7": system_metrics["B7"]["accuracy"],
                "accuracy_B6": system_metrics["B6"]["accuracy"],
                "accuracy_diff_pp": round((system_metrics["B7"]["accuracy"] - system_metrics["B6"]["accuracy"]) * 100.0, 2),
                "both_correct_n11": p2_res["contingency_matrix"]["both_correct_n11"],
                "both_incorrect_n00": p2_res["contingency_matrix"]["both_wrong_n00"],
                "b7_only_correct_n10": p2_res["contingency_matrix"]["treatment_only_correct_n10"],
                "comparator_only_correct_n01": p2_res["contingency_matrix"]["control_only_correct_n01"],
                "total_discordant": p2_res["contingency_matrix"]["total_discordant"],
                "mcnemar_exact_two_sided_p": p2_res["mcnemar_exact_two_sided_p"],
                "newcombe_paired_95_ci": p2_res["newcombe_paired_95_ci"],
                "is_significant_nominal_05": p2_res["mcnemar_exact_two_sided_p"] < 0.05,
            },
        },
        "secondary_hypotheses": {
            "H3_B6_vs_B5": {
                "comparison": "B6 Standard Dense RAG (Corrected) vs B5 Standalone Qwen3",
                "accuracy_B6": system_metrics["B6"]["accuracy"],
                "accuracy_B5": system_metrics["B5"]["accuracy"],
                "accuracy_diff_pp": round((system_metrics["B6"]["accuracy"] - system_metrics["B5"]["accuracy"]) * 100.0, 2),
                "both_correct_n11": h3_res["contingency_matrix"]["both_correct_n11"],
                "both_incorrect_n00": h3_res["contingency_matrix"]["both_wrong_n00"],
                "b6_only_correct_n10": h3_res["contingency_matrix"]["treatment_only_correct_n10"],
                "comparator_only_correct_n01": h3_res["contingency_matrix"]["control_only_correct_n01"],
                "total_discordant": h3_res["contingency_matrix"]["total_discordant"],
                "mcnemar_p_raw": h3_res["mcnemar_exact_two_sided_p"],
                "newcombe_paired_95_ci": h3_res["newcombe_paired_95_ci"],
                "bh_adjusted_p": bh_p[0],
                "hb_adjusted_p": hb_p[0],
                "bh_significant_05": bh_res[0][2],
            },
            "H4_B7_vs_Best_Traditional_B4": {
                "comparison": "B7 Proposed Verity AI vs Best Traditional (B4 Linear SVM)",
                "accuracy_B7": system_metrics["B7"]["accuracy"],
                "accuracy_B4": system_metrics["B4"]["accuracy"],
                "accuracy_diff_pp": round((system_metrics["B7"]["accuracy"] - system_metrics["B4"]["accuracy"]) * 100.0, 2),
                "both_correct_n11": h4_res["contingency_matrix"]["both_correct_n11"],
                "both_incorrect_n00": h4_res["contingency_matrix"]["both_wrong_n00"],
                "b7_only_correct_n10": h4_res["contingency_matrix"]["treatment_only_correct_n10"],
                "comparator_only_correct_n01": h4_res["contingency_matrix"]["control_only_correct_n01"],
                "total_discordant": h4_res["contingency_matrix"]["total_discordant"],
                "mcnemar_p_raw": h4_res["mcnemar_exact_two_sided_p"],
                "newcombe_paired_95_ci": h4_res["newcombe_paired_95_ci"],
                "bh_adjusted_p": bh_p[1],
                "hb_adjusted_p": hb_p[1],
                "bh_significant_05": bh_res[1][2],
                "qualification": "Tested on pooled out-of-fold predictions; subject to in-domain CV training dependence.",
            },
        },
    }

    # Print summary of statistical tests
    p1_d = stat_summary["primary_hypotheses"]["P1_B7_vs_B5"]
    p2_d = stat_summary["primary_hypotheses"]["P2_B7_vs_B6"]
    h3_d = stat_summary["secondary_hypotheses"]["H3_B6_vs_B5"]
    h4_d = stat_summary["secondary_hypotheses"]["H4_B7_vs_Best_Traditional_B4"]

    print(f"P1 (B7 vs B5): Diff={p1_d['accuracy_diff_pp']:+.2f} pp, p={p1_d['mcnemar_exact_two_sided_p']:.4e}, CI={p1_d['newcombe_paired_95_ci']}")
    print(f"P2 (B7 vs B6): Diff={p2_d['accuracy_diff_pp']:+.2f} pp, p={p2_d['mcnemar_exact_two_sided_p']:.4e}, CI={p2_d['newcombe_paired_95_ci']}")
    print(f"H3 (B6 vs B5): Diff={h3_d['accuracy_diff_pp']:+.2f} pp, p_raw={h3_d['mcnemar_p_raw']:.4e}, p_BH={h3_d['bh_adjusted_p']:.4e}")
    print(f"H4 (B7 vs B4): Diff={h4_d['accuracy_diff_pp']:+.2f} pp, p_raw={h4_d['mcnemar_p_raw']:.4e}, p_BH={h4_d['bh_adjusted_p']:.4e}")

    # 6. Save reports
    rep_dir = PROJECT_ROOT / "research/reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    auth_path = rep_dir / "step_10_4_1_authoritative_metrics.json"
    with open(auth_path, "w", encoding="utf-8") as f:
        json.dump(system_metrics, f, indent=2)
    print(f"Saved: {auth_path}")

    stat_path = rep_dir / "step_10_4_1_statistical_reconciliation.json"
    with open(stat_path, "w", encoding="utf-8") as f:
        json.dump(stat_summary, f, indent=2)
    print(f"Saved: {stat_path}")

    # Corrected Comparative Metrics CSV
    csv_rows = []
    for sid in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]:
        m = system_metrics[sid]
        csv_rows.append({
            "system_id": sid,
            "system_name": SYSTEM_NAMES[sid],
            "group": {"B1": "A", "B2": "A", "B3": "A", "B4": "A", "B5": "B", "B6": "C", "B7": "D"}[sid],
            "accuracy": f"{m['accuracy']:.4f}",
            "balanced_accuracy": f"{m['balanced_accuracy']:.4f}",
            "active_macro_precision": f"{m['active_macro_precision']:.4f}",
            "active_macro_recall": f"{m['active_macro_recall']:.4f}",
            "active_macro_f1": f"{m['active_macro_f1']:.4f}",
            "fixed_6class_macro_precision": f"{m['fixed_6class_macro_precision']:.4f}",
            "fixed_6class_macro_recall": f"{m['fixed_6class_macro_recall']:.4f}",
            "fixed_6class_macro_f1": f"{m['fixed_6class_macro_f1']:.4f}",
            "weighted_f1": f"{m['weighted_f1']:.4f}",
            "supported_precision": f"{m['supported_precision']:.4f}",
            "contradicted_recall": f"{m['contradicted_recall']:.4f}",
            "false_supported": m["false_supported_count"],
            "false_supported_on_contradicted": m["false_supported_on_contradicted"],
            "false_conflicting": m["false_conflicting_count"],
            "execution_failures": m["execution_failure_count"],
        })

    corr_csv_path = rep_dir / "step_10_4_1_corrected_comparative_metrics.csv"
    with open(corr_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Saved: {corr_csv_path}")

    # 7. Regenerate Figures
    print("\n[REGENERATING PUBLICATION FIGURES]")
    fig_dir = PROJECT_ROOT / "research/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    models = [f"{sid} ({SYSTEM_NAMES[sid]})" for sid in SYSTEM_FILES.keys()]
    colors = ["#4A90E2", "#50E3C2", "#F5A623", "#7ED321", "#9013FE", "#E67E22", "#D0021B"]

    # Fig 1: Accuracy comparison
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    accs = [system_metrics[sid]["accuracy"] * 100.0 for sid in SYSTEM_FILES.keys()]
    bars = ax.bar(models, accs, color=colors, edgecolor="black", linewidth=0.8)
    ax.set_ylabel("Verification Accuracy (%)", fontsize=12)
    ax.set_title("Canonical DEV Benchmark: Overall Accuracy Across Seven Systems", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 100)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.xticks(rotation=25, ha="right", fontsize=10)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_10_3_01_accuracy_comparison.png")
    plt.close()

    # Fig 2: Active macro F1 comparison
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
    plt.savefig(fig_dir / "fig_10_3_02_active_macro_f1.png")
    plt.close()

    # Fig 3: Fixed six-class macro F1 comparison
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
    plt.savefig(fig_dir / "fig_10_3_03_fixed_macro_f1.png")
    plt.close()

    # Fig 4: Weighted F1 comparison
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
    plt.savefig(fig_dir / "fig_10_3_04_weighted_f1.png")
    plt.close()

    # Fig 5: Precision, recall, and F1 grouped comparison
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    x = np.arange(len(models))
    width = 0.25
    precs = [system_metrics[sid]["active_macro_precision"] for sid in SYSTEM_FILES.keys()]
    recs = [system_metrics[sid]["active_macro_recall"] for sid in SYSTEM_FILES.keys()]
    f1s = [system_metrics[sid]["active_macro_f1"] for sid in SYSTEM_FILES.keys()]
    ax.bar(x - width, precs, width, label="Active Macro Precision", color="#2980B9")
    ax.bar(x, recs, width, label="Active Macro Recall (=BalAcc)", color="#E67E22")
    ax.bar(x + width, f1s, width, label="Active Macro F1", color="#27AE60")
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Active Macro Precision, Recall, and F1 Grouped Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_10_3_05_prf_grouped.png")
    plt.close()

    # Fig 6: Six-class confusion matrices
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), dpi=300)
    axes = axes.flatten()
    short_labels = ["SUP", "CON", "PAR", "INS", "CNF", "TEM"]
    for idx, sid in enumerate(SYSTEM_FILES.keys()):
        cm = np.array(system_metrics[sid]["confusion_matrix"])
        axes[idx].imshow(cm, cmap="Blues", interpolation="nearest")
        vmax = cm.max() if cm.max() > 0 else 1
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                color = "white" if cm[r, c] > (vmax / 2.0) else "black"
                axes[idx].text(c, r, str(cm[r, c]), ha="center", va="center", color=color, fontsize=9, fontweight="bold")
        axes[idx].set_xticks(range(len(short_labels)))
        axes[idx].set_xticklabels(short_labels, fontsize=9)
        axes[idx].set_yticks(range(len(short_labels)))
        axes[idx].set_yticklabels(short_labels, fontsize=9)
        axes[idx].set_title(f"{SYSTEM_NAMES[sid]} (Acc={system_metrics[sid]['accuracy']*100:.1f}%)", fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Predicted", fontsize=9)
        axes[idx].set_ylabel("True", fontsize=9)
    axes[7].axis("off")
    plt.suptitle("Six-Class Confusion Matrices across Seven Comparative Systems", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_10_3_06_confusion_matrices.png")
    plt.close()

    # Fig 7: Scheme-wise performance heatmap
    all_schemes = sorted(list(system_metrics["B7"]["scheme_accuracy"].keys()))
    scheme_mat = np.zeros((len(SYSTEM_FILES), len(all_schemes)))
    for r_idx, sid in enumerate(SYSTEM_FILES.keys()):
        for c_idx, s in enumerate(all_schemes):
            scheme_mat[r_idx, c_idx] = system_metrics[sid]["scheme_accuracy"].get(s, 0.0) * 100.0

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    im = ax.imshow(scheme_mat, cmap="YlGnBu", aspect="auto")
    for r in range(scheme_mat.shape[0]):
        for c in range(scheme_mat.shape[1]):
            val = scheme_mat[r, c]
            color = "white" if val > 65.0 else "black"
            ax.text(c, r, f"{val:.1f}", ha="center", va="center", color=color, fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(all_schemes)))
    ax.set_xticklabels(all_schemes, rotation=20, ha="right", fontsize=10)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=10)
    fig.colorbar(im, ax=ax, label="Accuracy (%)")
    ax.set_title("Scheme-Wise Verification Accuracy Heatmap (%)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_10_3_07_scheme_accuracy_heatmap.png")
    plt.close()

    # Fig 9: Safety false supported comparison
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    false_sups = [system_metrics[sid]["false_supported_count"] for sid in SYSTEM_FILES.keys()]
    bars = ax.bar(models, false_sups, color="#E74C3C", edgecolor="black", linewidth=0.8)
    ax.set_ylabel("False SUPPORTED Predictions (Lower is Safer)", fontsize=12)
    ax.set_title("Safety Comparison: False SUPPORTED Predictions on DEV", fontsize=14, fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.4, f"{int(h)}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.xticks(rotation=25, ha="right", fontsize=10)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_10_3_09_safety_false_supported.png")
    plt.close()

    # Fig 10: Primary architectural differences with Newcombe 95% CIs
    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
    comps = ["P1 (B7 vs B5)", "P2 (B7 vs Corrected B6)"]
    diffs = [
        stat_summary["primary_hypotheses"]["P1_B7_vs_B5"]["accuracy_diff_pp"],
        stat_summary["primary_hypotheses"]["P2_B7_vs_B6"]["accuracy_diff_pp"],
    ]
    ci_p1 = stat_summary["primary_hypotheses"]["P1_B7_vs_B5"]["newcombe_paired_95_ci"]
    ci_p2 = stat_summary["primary_hypotheses"]["P2_B7_vs_B6"]["newcombe_paired_95_ci"]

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
    plt.savefig(fig_dir / "fig_10_3_10_paired_accuracy_differences.png")
    plt.close()

    print("[SUCCESS] All figures regenerated successfully.")
    return system_metrics, stat_summary


if __name__ == "__main__":
    run_full_reconstruction()

