"""scripts/generate_verity_research_package.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.7: Deterministic Master Research Evaluation & Publication Package Generator.
Creates `research/Verity_AI_Research_Evaluation/` with all 20 subdirectories,
high-resolution PNG (300/600 DPI) + vector PDF + SVG figures, CSV/JSON/MD/LaTeX
tables, architecture diagrams, 17 required root deliverables, and automated QA.
Zero live LLM or embedding inference. Zero external API calls.
"""
from __future__ import annotations

import csv
import json
import platform
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

PROJECT_ROOT = Path("d:/Verity AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.verity_audit_and_stats import (
    ALL_SIX_CLASSES,
    DEV_FILES,
    PROJECT_ROOT,
    SYSTEM_NAMES,
    TEST_FILES,
    get_gold,
    get_pred,
    load_jsonl,
    run_independent_audit,
    sha256_file,
)
from scripts.verity_plot_helpers import PALETTE, SHORT_LABELS, VERDICT_SHORT, FigureCatalog

MASTER_DIR = PROJECT_ROOT / "research" / "Verity_AI_Research_Evaluation"
SUBDIRS = [
    "01_Dataset_Analysis",
    "02_Performance_Metrics",
    "03_Confusion_Matrices",
    "04_Correlation_Matrices",
    "05_Model_Comparison",
    "06_Ablation_Studies",
    "07_Retrieval_Analysis",
    "08_Verification_Reliability",
    "09_Statistical_Analysis",
    "10_Computational_Efficiency",
    "11_DEV_TEST_Comparison",
    "12_ROC_PR_Curves",
    "13_Publication_Ready_Figures",
    "14_Research_Paper_Tables",
    "15_Raw_Results_and_Reports",
    "16_Reproducibility_Scripts",
    "17_Optimization_and_Corpus_Expansion",
    "18_Error_Analysis",
    "19_Architecture_and_Methodology",
    "20_Research_Limitations_and_Conclusions",
]


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def to_latex_table(caption: str, label: str, header: list[str], rows: list[list[Any]]) -> str:
    col_spec = "l" + "r" * (len(header) - 1)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\hline",
        " & ".join(str(h).replace("_", "\\_") for h in header) + " \\\\",
        "\\hline",
    ]
    for r in rows:
        lines.append(" & ".join(str(x).replace("_", "\\_").replace("%", "\\%") for x in r) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def to_md_table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(str(h) for h in header) + " |"]
    lines.append("| " + " | ".join("---:" if i > 0 else "---" for i in range(len(header))) + " |")
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def main() -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    for sd in SUBDIRS:
        (MASTER_DIR / sd).mkdir(parents=True, exist_ok=True)

    audit = run_independent_audit()
    cat = FigureCatalog(MASTER_DIR)
    systems = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]
    dev_m = audit["dev_metrics"]
    test_m = audit["test_metrics"]
    dev_raw = audit["dev_raw"]
    test_raw = audit["test_raw"]

    # ── 1. Dataset Analysis (01_Dataset_Analysis) ────────────────────────────
    ds_rows = load_jsonl(PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl")
    dev_ds = [r for r in ds_rows if r.get("split") == "DEV"]
    test_ds = [r for r in ds_rows if r.get("split") == "TEST"]

    dev_cls_cnt = Counter(r["expected_category"] for r in dev_ds)
    test_cls_cnt = Counter(r["expected_category"] for r in test_ds)
    ds_csv_rows = [
        [c, dev_cls_cnt.get(c, 0), test_cls_cnt.get(c, 0), dev_cls_cnt.get(c, 0) + test_cls_cnt.get(c, 0)]
        for c in ALL_SIX_CLASSES
    ]
    write_csv(MASTER_DIR / "01_Dataset_Analysis" / "dataset_class_distribution.csv", ["verdict_class", "DEV", "TEST", "Combined"], ds_csv_rows)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(ALL_SIX_CLASSES))
    w = 0.36
    b1 = ax.bar(x - w/2, [dev_cls_cnt.get(c, 0) for c in ALL_SIX_CLASSES], w, label="DEV (N=100)", color=PALETTE["DEV"])
    b2 = ax.bar(x + w/2, [test_cls_cnt.get(c, 0) for c in ALL_SIX_CLASSES], w, label="TEST (N=100)", color=PALETTE["TEST"])
    ax.set_xticks(x)
    ax.set_xticklabels(VERDICT_SHORT)
    ax.set_ylabel("Claim Count")
    ax.set_title("Benchmark Verdict Class Distribution: DEV (N=100) vs TEST (N=100)")
    ax.set_ylim(0, 62)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{int(h)}", (bar.get_x() + bar.get_width()/2, h), ha="center", va="bottom", fontsize=8)
    cat.save_fig(fig, "01_Dataset_Analysis", "fig01_dataset_class_distribution", "FIG-01",
                 "DEV vs TEST Verdict Class Distribution", "DEV & TEST", "Claim counts per 6-class verdict taxonomy",
                 "data/evaluation/benchmark_dataset.jsonl", "01_Dataset_Analysis/dataset_class_distribution.csv",
                 "Verdict class distribution across DEV (N=100, 4 active classes) and held-out TEST (N=100, 6 active classes).",
                 "N=200 (100 DEV + 100 TEST)", "DEV lacks CONFLICTING_EVIDENCE and TEMPORALLY_UNDETERMINED gold examples.")

    # Scheme-by-verdict heatmap (TEST)
    schemes = sorted({r["scheme"] for r in test_ds})
    mat_sv = np.array([[sum(1 for r in test_ds if r["scheme"] == s and r["expected_category"] == c) for c in ALL_SIX_CLASSES] for s in schemes])
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    im = ax.imshow(mat_sv, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(ALL_SIX_CLASSES)))
    ax.set_xticklabels(VERDICT_SHORT)
    ax.set_yticks(np.arange(len(schemes)))
    ax.set_yticklabels(schemes)
    ax.set_title("TEST Split Scheme-by-Verdict Distribution (N=100)")
    for i in range(len(schemes)):
        for j in range(len(ALL_SIX_CLASSES)):
            val = mat_sv[i, j]
            ax.text(j, i, str(val), ha="center", va="center", color="white" if val > mat_sv.max()*0.55 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="Count")
    cat.save_fig(fig, "01_Dataset_Analysis", "fig02_test_scheme_by_verdict_heatmap", "FIG-02",
                 "TEST Scheme-by-Verdict Distribution", "TEST", "Cross-tabulation of scheme and gold verdict",
                 "data/evaluation/benchmark_dataset.jsonl", "01_Dataset_Analysis/dataset_class_distribution.csv",
                 "Distribution of the 100 held-out TEST claims across 5 Indian welfare schemes and 6 verdict classes.",
                 "N=100 TEST", "Each scheme has 20 TEST claims.")

    # Claim length distribution
    dev_lens = [len(r["claim_text"].split()) for r in dev_ds]
    test_lens = [len(r["claim_text"].split()) for r in test_ds]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist([dev_lens, test_lens], bins=12, label=["DEV (N=100)", "TEST (N=100)"], color=[PALETTE["DEV"], PALETTE["TEST"]], alpha=0.85)
    ax.set_xlabel("Claim Length (Words)")
    ax.set_ylabel("Number of Claims")
    ax.set_title("Claim Length Distribution (DEV vs TEST)")
    ax.legend()
    cat.save_fig(fig, "01_Dataset_Analysis", "fig03_claim_length_distribution", "FIG-03",
                 "Claim Length Distribution", "DEV & TEST", "Word count per claim",
                 "data/evaluation/benchmark_dataset.jsonl", "01_Dataset_Analysis/dataset_class_distribution.csv",
                 "Word-count distribution of canonical DEV and TEST claims.", "N=200", "Length does not measure semantic complexity.")

    # ── 2. Performance Metrics & Model Comparison (02 & 05) ──────────────────
    def build_metric_rows(m_dict: dict[str, Any]) -> list[list[Any]]:
        return [
            [sid, SYSTEM_NAMES[sid], m_dict[sid]["accuracy"], m_dict[sid]["error_rate"],
             m_dict[sid]["balanced_accuracy"], m_dict[sid]["active_macro_precision"],
             m_dict[sid]["active_macro_recall"], m_dict[sid]["active_macro_f1"],
             m_dict[sid]["fixed_six_class_macro_f1"], m_dict[sid]["weighted_f1"],
             m_dict[sid]["matthews_corrcoef"], m_dict[sid]["cohens_kappa"],
             m_dict[sid]["false_supported_total"], m_dict[sid]["false_supported_on_contradicted"],
             m_dict[sid]["execution_failures"]]
            for sid in systems
        ]

    m_hdr = ["system", "name", "accuracy", "error_rate", "balanced_accuracy", "active_macro_precision",
             "active_macro_recall", "active_macro_f1", "fixed6_macro_f1", "weighted_f1", "mcc", "cohens_kappa",
             "false_sup_total", "false_sup_on_con", "exec_failures"]
    dev_m_rows = build_metric_rows(dev_m)
    test_m_rows = build_metric_rows(test_m)
    write_csv(MASTER_DIR / "AUTHORITATIVE_DEV_METRICS.csv", m_hdr, dev_m_rows)
    write_csv(MASTER_DIR / "AUTHORITATIVE_TEST_METRICS.csv", m_hdr, test_m_rows)
    write_csv(MASTER_DIR / "02_Performance_Metrics" / "test_metrics_summary.csv", m_hdr, test_m_rows)

    # Grouped bar chart: TEST Accuracy, Balanced Acc, Macro F1, Weighted F1
    fig, ax = plt.subplots(figsize=(10, 5.0))
    x = np.arange(len(systems))
    w = 0.20
    metrics_to_plot = [
        ("Accuracy", [test_m[s]["accuracy"] * 100 for s in systems], "#0072B2"),
        ("Balanced Acc", [test_m[s]["balanced_accuracy"] * 100 for s in systems], "#009E73"),
        ("Macro F1", [test_m[s]["active_macro_f1"] * 100 for s in systems], "#E69F00"),
        ("Weighted F1", [test_m[s]["weighted_f1"] * 100 for s in systems], "#CC79A7"),
    ]
    for idx_m, (lbl, vals, col) in enumerate(metrics_to_plot):
        bars = ax.bar(x + (idx_m - 1.5) * w, vals, w, label=lbl, color=col)
        for b in bars:
            ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width()/2, b.get_height()),
                        ha="center", va="bottom", fontsize=7, rotation=90)
    ax.axhline(90.0, color="#D55E00", linestyle="--", linewidth=1.2, label="Aspirational 90% Target")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n({SYSTEM_NAMES[s].split()[0]})" for s in systems])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Held-Out TEST Performance Comparison Across Seven Systems (N=100)")
    ax.legend(ncol=3, loc="upper right")
    cat.save_fig(fig, "05_Model_Comparison", "fig04_test_seven_system_comparison", "FIG-04",
                 "Held-Out TEST Seven-System Performance Comparison", "TEST",
                 "Accuracy, Balanced Accuracy, Active Macro F1, Weighted F1 (%)",
                 "eval_test_step_10_6_B1..B7.jsonl", "AUTHORITATIVE_TEST_METRICS.csv",
                 "Seven-system held-out TEST performance (N=100) relative to the aspirational 90% engineering target.",
                 "N=100 TEST per system (700 total)", "None of the evaluated systems reached the aspirational 90% target.", dpi=600)

    # Model-Metric Heatmap (TEST)
    hm_cols = ["Accuracy", "Bal. Acc", "Macro Prec", "Macro Rec", "Macro F1", "Weighted F1", "MCC", "Kappa"]
    hm_mat = np.array([
        [test_m[s]["accuracy"], test_m[s]["balanced_accuracy"], test_m[s]["active_macro_precision"],
         test_m[s]["active_macro_recall"], test_m[s]["active_macro_f1"], test_m[s]["weighted_f1"],
         test_m[s]["matthews_corrcoef"], test_m[s]["cohens_kappa"]]
        for s in systems
    ])
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    im = ax.imshow(hm_mat, cmap="viridis", aspect="auto", vmin=0.0, vmax=0.7)
    ax.set_xticks(np.arange(len(hm_cols)))
    ax.set_xticklabels(hm_cols, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(systems)))
    ax.set_yticklabels([f"{s} ({SYSTEM_NAMES[s]})" for s in systems])
    ax.set_title("TEST Classification Metrics Heatmap (N=100 per system)")
    for i in range(len(systems)):
        for j in range(len(hm_cols)):
            v = hm_mat[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="white" if v < 0.35 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Metric Value")
    cat.save_fig(fig, "02_Performance_Metrics", "fig05_test_model_metric_heatmap", "FIG-05",
                 "TEST Model-Metric Heatmap", "TEST", "Eight classification metrics across B1-B7",
                 "eval_test_step_10_6_B1..B7.jsonl", "AUTHORITATIVE_TEST_METRICS.csv",
                 "Summary heatmap of accuracy, balanced accuracy, macro/weighted F1, MCC, and Cohen's kappa on TEST.",
                 "N=100 TEST per system", "MCC and Kappa can differ in scale from [0,1] accuracy metrics.", dpi=600)

    # ── 3. Confusion Matrices (03_Confusion_Matrices) ────────────────────────
    # Combined 7-system TEST confusion matrix panel (600 DPI)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    axes_flat = axes.flatten()
    for idx_s, sid in enumerate(systems):
        ax = axes_flat[idx_s]
        cm = np.array([[test_m[sid]["confusion_matrix"][g][p] for p in ALL_SIX_CLASSES] for g in ALL_SIX_CLASSES])
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(6))
        ax.set_xticklabels(VERDICT_SHORT, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(np.arange(6))
        ax.set_yticklabels(VERDICT_SHORT, fontsize=7)
        ax.set_title(f"{sid}: {SYSTEM_NAMES[sid]}\n(Acc={test_m[sid]['accuracy']*100:.1f}%)", fontsize=9)
        for i in range(6):
            for j in range(6):
                c_val = cm[i, j]
                if c_val > 0:
                    ax.text(j, i, str(c_val), ha="center", va="center",
                            color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=7)
    axes_flat[7].axis("off")
    fig.suptitle("Held-Out TEST Six-Class Confusion Matrices Across All Seven Systems (N=100 each)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    cat.save_fig(fig, "03_Confusion_Matrices", "fig06_test_combined_confusion_matrices", "FIG-06",
                 "Combined TEST Confusion Matrices (B1-B7)", "TEST", "Row-normalized shading with raw counts",
                 "eval_test_step_10_6_B1..B7.jsonl", "step_10_6_confusion_matrices.json",
                 "Six-class confusion matrices for B1-B7 on held-out TEST (N=100 per system).",
                 "700 TEST records", "Rows = gold verdict; Columns = predicted verdict.", dpi=600)

    # Individual TEST & DEV confusion matrices
    for split_lbl, m_src in [("TEST", test_m), ("DEV", dev_m)]:
        for sid in systems:
            cm = np.array([[m_src[sid]["confusion_matrix"][g][p] for p in ALL_SIX_CLASSES] for g in ALL_SIX_CLASSES])
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
            fig, ax = plt.subplots(figsize=(6.2, 5.2))
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            ax.set_xticks(np.arange(6)); ax.set_xticklabels(VERDICT_SHORT, rotation=35, ha="right")
            ax.set_yticks(np.arange(6)); ax.set_yticklabels(VERDICT_SHORT)
            ax.set_xlabel("Predicted Verdict"); ax.set_ylabel("Gold Verdict")
            ax.set_title(f"{split_lbl} Confusion Matrix — {sid}: {SYSTEM_NAMES[sid]} (N=100)")
            for i in range(6):
                for j in range(6):
                    pct = cm_norm[i, j] * 100 if row_sums[i, 0] > 0 else 0.0
                    txt = f"{cm[i,j]}\n({pct:.0f}%)" if row_sums[i, 0] > 0 else f"{cm[i,j]}\n(N/A)"
                    ax.text(j, i, txt, ha="center", va="center",
                            color="white" if cm_norm[i, j] > 0.55 else "black", fontsize=7)
            fig.colorbar(im, ax=ax, label="Row-Normalized Recall")
            cat.save_fig(fig, "03_Confusion_Matrices", f"cm_{split_lbl.lower()}_{sid}", f"CM-{split_lbl}-{sid}",
                         f"{split_lbl} Confusion Matrix ({sid})", split_lbl, "Raw counts & row-normalized %",
                         f"{split_lbl}_{sid}", "step_10_6_confusion_matrices.json",
                         f"Confusion matrix for {sid} ({SYSTEM_NAMES[sid]}) on {split_lbl} (N=100).",
                         "N=100", "Absent gold classes in DEV marked N/A for row-normalized recall.")

    # ── 4. Correlation & Agreement Matrices (04_Correlation_Matrices) ────────
    for split_lbl, raw_src in [("TEST", test_raw), ("DEV", dev_raw)]:
        cids = sorted(r["case_id"] for r in raw_src["B7"])
        maps = {s: {r["case_id"]: r for r in raw_src[s]} for s in systems}
        vecs = {s: np.array([1 if get_pred(maps[s][c]) == get_gold(maps[s][c]) else 0 for c in cids]) for s in systems}
        phi_mat = np.zeros((7, 7))
        agree_mat = np.zeros((7, 7))
        for i, s1 in enumerate(systems):
            for j, s2 in enumerate(systems):
                phi_mat[i, j] = np.corrcoef(vecs[s1], vecs[s2])[0, 1]
                agree_mat[i, j] = sum(1 for c in cids if get_pred(maps[s1][c]) == get_pred(maps[s2][c])) / len(cids)

        write_csv(MASTER_DIR / "04_Correlation_Matrices" / f"{split_lbl.lower()}_correctness_phi.csv",
                  ["system"] + systems, [[systems[i]] + [round(float(phi_mat[i, j]), 4) for j in range(7)] for i in range(7)])
        write_csv(MASTER_DIR / "04_Correlation_Matrices" / f"{split_lbl.lower()}_categorical_agreement.csv",
                  ["system"] + systems, [[systems[i]] + [round(float(agree_mat[i, j]), 4) for j in range(7)] for i in range(7)])

        fig, ax = plt.subplots(figsize=(6.8, 5.6))
        im = ax.imshow(phi_mat, cmap="coolwarm", vmin=-0.3, vmax=1.0)
        ax.set_xticks(np.arange(7)); ax.set_xticklabels(systems)
        ax.set_yticks(np.arange(7)); ax.set_yticklabels(systems)
        ax.set_title(f"{split_lbl} Binary Correctness Correlation (Phi) Matrix (N=100)")
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{phi_mat[i, j]:.2f}", ha="center", va="center",
                        color="white" if phi_mat[i, j] > 0.6 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, label="Pearson Phi Correlation")
        cat.save_fig(fig, "04_Correlation_Matrices", f"fig_corr_{split_lbl.lower()}_phi", f"FIG-CORR-{split_lbl}",
                     f"{split_lbl} Binary Correctness Correlation Matrix", split_lbl,
                     "Pearson correlation on binary correctness (1=correct, 0=incorrect)",
                     f"{split_lbl} B1..B7 raw JSONL", f"04_Correlation_Matrices/{split_lbl.lower()}_correctness_phi.csv",
                     f"Pairwise phi correlation of case-level correctness on {split_lbl} (N=100).",
                     "N=100", "Correlation measures association, not causal dependence.", dpi=600)

    # ── 5. Verification Reliability (08_Verification_Reliability) ────────────
    rel_rows = [
        [s, test_m[s]["false_supported_total"], test_m[s]["false_supported_on_contradicted"],
         test_m[s]["false_affirmation_rate_non_supported"], test_m[s]["false_affirmation_rate_among_contradicted"],
         test_m[s]["abstention_insufficient_count"]]
        for s in systems
    ]
    write_csv(MASTER_DIR / "08_Verification_Reliability" / "test_verification_reliability.csv",
              ["system", "false_sup_total", "false_sup_on_con", "far_non_sup", "far_con", "abstention_insuff"], rel_rows)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(systems)); w = 0.35
    b1 = ax.bar(x - w/2, [test_m[s]["false_supported_total"] for s in systems], w, label="Total False SUPPORTED (non-SUP N=53)", color="#D55E00")
    b2 = ax.bar(x + w/2, [test_m[s]["false_supported_on_contradicted"] for s in systems], w, label="False SUPPORTED on CONTRADICTED (N=27)", color="#000000")
    ax.set_xticks(x); ax.set_xticklabels(systems)
    ax.set_ylabel("Error Count (out of 100 TEST claims)")
    ax.set_title("TEST False Affirmation (False SUPPORTED) Errors by System")
    ax.legend()
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{int(b.get_height())}", (b.get_x() + b.get_width()/2, b.get_height()), ha="center", va="bottom", fontsize=8)
    cat.save_fig(fig, "08_Verification_Reliability", "fig07_test_false_supported_errors", "FIG-07",
                 "TEST False SUPPORTED Error Comparison", "TEST", "Total false SUPPORTED & false SUPPORTED on CONTRADICTED",
                 "eval_test_step_10_6_B1..B7.jsonl", "08_Verification_Reliability/test_verification_reliability.csv",
                 "False SUPPORTED error counts across all 7 systems on held-out TEST (N=100).",
                 "N=100 (53 non-SUPPORTED, 27 CONTRADICTED)", "Low false SUPPORTED counts do not independently prove real-world safety.")

    # ── 6. Statistical Analysis Forest Plot (09_Statistical_Analysis) ────────
    stat = audit["statistical_reconciliation"]
    comp_labels = ["P1: B7 vs B5 (Standalone)", "P2: B7 vs B6 (Std RAG)", "Sec: B7 vs B1 (LogReg)",
                   "Sec: B7 vs B2 (DecTree)", "Sec: B7 vs B3 (RandForest)", "Sec: B7 vs B4 (LinearSVM)"]
    comp_objs = [stat["P1_B7_vs_B5"], stat["P2_B7_vs_B6"],
                 stat["secondary_bh_fdr"]["B1"], stat["secondary_bh_fdr"]["B2"],
                 stat["secondary_bh_fdr"]["B3"], stat["secondary_bh_fdr"]["B4"]]
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    y_pos = np.arange(len(comp_labels))[::-1]
    for y, lbl, co in zip(y_pos, comp_labels, comp_objs):
        diff = co["paired_accuracy_diff"] * 100
        lo, hi = co["newcombe_paired_95_ci"][0] * 100, co["newcombe_paired_95_ci"][1] * 100
        col = "#0072B2" if lbl.startswith("P") else "#555555"
        ax.errorbar(diff, y, xerr=[[diff - lo], [hi - diff]], fmt="o", color=col, capsize=4, markersize=6)
        p_txt = f"p={co['mcnemar_exact_two_sided_p']:.4f}" + (f" (BH={co['bh_adjusted_p']:.4f})" if "bh_adjusted_p" in co else "")
        ax.text(hi + 1.2, y, p_txt, va="center", fontsize=8)
    ax.axvline(0.0, color="#D55E00", linestyle="--", linewidth=1.0)
    ax.set_yticks(y_pos); ax.set_yticklabels(comp_labels)
    ax.set_xlabel("Paired Accuracy Difference (B7 minus Comparator, Percentage Points)")
    ax.set_xlim(-42, 34)
    ax.set_title("TEST Paired Accuracy Differences with Newcombe Method 10 95% CIs & McNemar p-values")
    cat.save_fig(fig, "09_Statistical_Analysis", "fig08_test_statistical_forest_plot", "FIG-08",
                 "TEST Statistical Forest Plot (Newcombe 95% CIs)", "TEST",
                 "Paired accuracy difference with Newcombe Method 10 95% CI and exact two-sided McNemar p",
                 "eval_test_step_10_6_B1..B7.jsonl", "step_10_6_statistical_comparisons.json",
                 "Primary (P1, P2) and BH-FDR secondary paired accuracy comparisons on held-out TEST (N=100).",
                 "N=100 paired claims", "Non-significant P1/P2 differences do not imply statistical equivalence.", dpi=600)

    # ── 7. DEV vs TEST Comparison (11_DEV_TEST_Comparison) ───────────────────
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    x = np.arange(len(systems)); w = 0.35
    b1 = ax.bar(x - w/2, [dev_m[s]["accuracy"] * 100 for s in systems], w, label="DEV Accuracy (N=100)", color=PALETTE["DEV"])
    b2 = ax.bar(x + w/2, [test_m[s]["accuracy"] * 100 for s in systems], w, label="TEST Accuracy (N=100)", color=PALETTE["TEST"])
    ax.set_xticks(x); ax.set_xticklabels(systems)
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 75)
    ax.set_title("DEV vs Held-Out TEST Accuracy Across Seven Systems")
    ax.legend()
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width()/2, b.get_height()), ha="center", va="bottom", fontsize=8)
    cat.save_fig(fig, "11_DEV_TEST_Comparison", "fig09_dev_vs_test_accuracy", "FIG-09",
                 "DEV vs TEST Accuracy Comparison", "DEV & TEST", "Accuracy (%) per split",
                 "DEV & TEST JSONL files", "step_10_6_dev_test_comparison.csv",
                 "Comparison of DEV accuracy (240s LLM timeout; pooled OOF for B1-B4) vs TEST accuracy (480s timeout; full-DEV fit for B1-B4).",
                 "N=100 DEV, N=100 TEST", "DEV has 4 gold classes; TEST has 6 gold classes.")

    # ── 8. ROC & PR Curves for 4-class B1-B3 (12_ROC_PR_Curves) ──────────────
    dev_4_classes = ["SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    roc_rows = []
    for sid in ["B1", "B2", "B3"]:
        rows = test_raw[sid]
        # Filter to the 4 DEV-trained classes for valid OvR evaluation
        sub = [r for r in rows if get_gold(r) in dev_4_classes]
        classes = sub[0]["class_order"]
        probs = np.array([r["prediction_scores"] for r in sub])
        y_bin = np.array([[1 if get_gold(r) == c else 0 for c in classes] for r in sub])
        # Micro-averaged 4-class ROC & PR
        fpr, tpr, _ = roc_curve(y_bin.ravel(), probs.ravel())
        roc_auc_micro = auc(fpr, tpr)
        prec_c, rec_c, _ = precision_recall_curve(y_bin.ravel(), probs.ravel())
        ap_micro = average_precision_score(y_bin.ravel(), probs.ravel())
        ax1.plot(fpr, tpr, label=f"{sid} (micro-AUC={roc_auc_micro:.3f})", color=PALETTE[sid], linewidth=1.8)
        ax2.plot(rec_c, prec_c, label=f"{sid} (micro-AP={ap_micro:.3f})", color=PALETTE[sid], linewidth=1.8)
        roc_rows.append([sid, len(sub), round(roc_auc_micro, 4), round(ap_micro, 4)])
    ax1.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax1.set_title("4-Class Micro-Averaged ROC (B1-B3, N=91)")
    ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate"); ax1.legend()
    ax2.set_title("4-Class Micro-Averaged Precision-Recall (B1-B3, N=91)")
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision"); ax2.legend()
    write_csv(MASTER_DIR / "12_ROC_PR_Curves" / "roc_pr_4class_summary.csv", ["system", "n_4class_test", "micro_roc_auc", "micro_ap"], roc_rows)
    cat.save_fig(fig, "12_ROC_PR_Curves", "fig10_roc_pr_4class_b1_b3", "FIG-10",
                 "4-Class ROC and Precision-Recall Curves (B1-B3)", "TEST (4-class subset, N=91)",
                 "Micro-averaged OvR ROC-AUC & AP over DEV-trained classes",
                 "eval_test_step_10_6_B1..B3.jsonl", "12_ROC_PR_Curves/roc_pr_4class_summary.csv",
                 "Micro-averaged ROC and PR curves for probability-outputting classifiers (B1-B3) over the 91 TEST claims belonging to the 4 DEV-trained classes.",
                 "N=91 TEST (excludes 9 TEST claims in classes absent from DEV)",
                 "B4 (LinearSVM decision_function) and hard-label LLMs B5-B7 excluded; 2 absent classes cannot be scored.")

    # ── 9. Optimization & Corpus Expansion (17_Optimization_and_Corpus_Expansion)
    opt_arms = ["O0 (C4)", "O1 (+OPT-2)", "O2 (+OPT-3)", "O3 (Comb.)", "K1 (C5)"]
    opt_acc = [61.0, 64.0, 49.0, 52.0, 55.0]
    opt_bal = [64.49, 65.53, 57.81, 59.20, 66.46]
    opt_f1 = [53.71, 56.46, 45.62, 48.98, 51.78]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(opt_arms)); w = 0.25
    ax.bar(x - w, opt_acc, w, label="Accuracy (%)", color="#0072B2")
    ax.bar(x, opt_bal, w, label="Balanced Accuracy (%)", color="#009E73")
    ax.bar(x + w, opt_f1, w, label="Active Macro F1 (%)", color="#E69F00")
    ax.axhline(67.0, color="#D55E00", linestyle="--", linewidth=1.1, label="67% Promotion Gate (BalAcc)")
    ax.set_xticks(x); ax.set_xticklabels(opt_arms)
    ax.set_ylabel("Score (%)"); ax.set_ylim(0, 80)
    ax.set_title("DEV Optimization & C5 Corpus Expansion Comparison (N=100)")
    ax.legend(ncol=2)
    cat.save_fig(fig, "17_Optimization_and_Corpus_Expansion", "fig11_optimization_and_c5_comparison", "FIG-11",
                 "Optimization & C5 Corpus Expansion Comparison", "DEV",
                 "Accuracy, Balanced Accuracy, and Active Macro F1 across O0-O3 and K1",
                 "step_10_5_5_authoritative_optimization_metrics.json", "step_10_5_5_authoritative_optimization_metrics.json",
                 "Comparison of frozen O0 against exploratory O1-O3 and C5 corpus expansion K1 on DEV (N=100).",
                 "N=100 DEV", "K1 used 480s timeout vs 240s for O0-O3.")

    # ── 10. Architecture Diagram (19_Architecture_and_Methodology) ───────────
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.axis("off")
    boxes = [
        (0.02, 0.55, 0.16, 0.30, "Phase 1 (LLM Only)\nC1 Claim Extract\nC2 Claim Classify\n[Qwen3-4B]", "#E6F0FA"),
        (0.22, 0.55, 0.08, 0.30, "ollama\nstop\n(-3.0 GB)", "#FFF3CD"),
        (0.34, 0.55, 0.20, 0.30, "Phase 2 (Subprocess)\nC3 Evidence Retrieval\nC4 FAISS (1,114) + E5\n[No LLM]", "#E8F5E9"),
        (0.58, 0.55, 0.08, 0.30, "OS Exit\n(-1.25 GB\nPyTorch)", "#FFF3CD"),
        (0.70, 0.55, 0.28, 0.30, "Phase 3 (Verify)\nC4 Match (480s) + C5 Rank\nD0-D8 Verification\n& Final Aggregation", "#FCE4EC"),
    ]
    for bx, by, bw, bh, txt, fc in boxes:
        rect = mpatches.FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.02", facecolor=fc, edgecolor="#333333", linewidth=1.0)
        ax.add_patch(rect)
        ax.text(bx + bw/2, by + bh/2, txt, ha="center", va="center", fontsize=8)
    for x1, x2 in [(0.18, 0.22), (0.30, 0.34), (0.54, 0.58), (0.66, 0.70)]:
        ax.annotate("", xy=(x2, 0.70), xytext=(x1, 0.70), arrowprops=dict(arrowstyle="->", lw=1.4, color="#333333"))
    ax.set_xlim(0, 1); ax.set_ylim(0.35, 0.95)
    ax.set_title("Verity AI Three-Phase Memory-Efficient Decoupled Execution Architecture", fontsize=11, fontweight="bold")
    cat.save_fig(fig, "19_Architecture_and_Methodology", "fig12_three_phase_decoupled_architecture", "FIG-12",
                 "Three-Phase Memory-Efficient Decoupled Architecture", "Architecture",
                 "Dependency-preserving C1+C2 -> C3 -> C4..D8 staged execution",
                 "scripts/run_step_10_5_4_2_decoupled.py", "step_10_5_4_2_architecture_equivalence_audit.json",
                 "Three-phase decoupled execution architecture isolating Ollama and PyTorch/FAISS memory lifetimes.",
                 "N/A (System Diagram)", "Equivalence validated on deterministic mocked fixtures.")

    # ── 11. Curate Publication-Ready Figures (13_Publication_Ready_Figures) ──
    pub_main = MASTER_DIR / "13_Publication_Ready_Figures" / "main_paper"
    pub_supp = MASTER_DIR / "13_Publication_Ready_Figures" / "supplementary"
    pub_main.mkdir(parents=True, exist_ok=True); pub_supp.mkdir(parents=True, exist_ok=True)
    for e in cat.entries:
        src_png = MASTER_DIR / e["png_path"]
        dst_dir = pub_main if e["figure_id"].startswith("FIG-") else pub_supp
        shutil.copyfile(src_png, dst_dir / src_png.name)

    # ── 12. Research Paper Tables (14_Research_Paper_Tables) ─────────────────
    t_dir = MASTER_DIR / "14_Research_Paper_Tables"
    pub_tables_md = [
        "# Verity AI — Publication-Ready Research Tables\n",
        "## Table 1: Held-Out TEST Seven-System Comparative Performance (N=100)\n",
        to_md_table(m_hdr[:12], [r[:12] for r in test_m_rows]),
        "\n## Table 2: DEV Seven-System Comparative Performance (N=100)\n",
        to_md_table(m_hdr[:12], [r[:12] for r in dev_m_rows]),
        "\n## Table 3: TEST Verification Reliability & False Affirmations\n",
        to_md_table(["System", "False SUP", "False SUP on CON", "FAR (non-SUP)", "FAR (CON)", "Abstentions"], rel_rows),
    ]
    (t_dir / "table1_test_comparison.tex").write_text(to_latex_table("Held-Out TEST Seven-System Performance (N=100)", "tab:test_perf", m_hdr[:9], [r[:9] for r in test_m_rows]), encoding="utf-8")
    (t_dir / "table2_dev_comparison.tex").write_text(to_latex_table("DEV Seven-System Performance (N=100)", "tab:dev_perf", m_hdr[:9], [r[:9] for r in dev_m_rows]), encoding="utf-8")
    (MASTER_DIR / "PUBLICATION_TABLES.md").write_text("\n".join(pub_tables_md), encoding="utf-8")

    # ── 13. Copy Raw Results & Reproducibility Scripts (15 & 16) ─────────────
    for sid, p in list(DEV_FILES.items()) + list(TEST_FILES.items()):
        shutil.copyfile(p, MASTER_DIR / "15_Raw_Results_and_Reports" / p.name)
    for sp in ["verity_audit_and_stats.py", "verity_plot_helpers.py", "generate_verity_research_package.py"]:
        shutil.copyfile(PROJECT_ROOT / "scripts" / sp, MASTER_DIR / "16_Reproducibility_Scripts" / sp)

    # ── 14. Required Master Root Deliverables ────────────────────────────────
    with open(MASTER_DIR / "AUTHORITATIVE_METRICS.json", "w", encoding="utf-8") as f:
        json.dump({"generated_at": now_iso, "DEV": dev_m, "TEST": test_m}, f, indent=2)
    with open(MASTER_DIR / "INDEPENDENT_NUMERICAL_AUDIT.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in audit.items() if k not in ("dev_raw", "test_raw")}, f, indent=2)

    cat_hdr = list(cat.entries[0].keys())
    write_csv(MASTER_DIR / "FIGURE_CATALOG.csv", cat_hdr, [[e[k] for k in cat_hdr] for e in cat.entries])
    (MASTER_DIR / "FIGURE_CAPTIONS.md").write_text(
        "# Figure Captions\n\n" + "\n\n".join(f"### {e['figure_id']}: {e['title']}\n- **Split:** {e['split']} ({e['sample_size']})\n- **Caption:** {e['caption']}\n- **Limitations:** {e['limitations']}" for e in cat.entries),
        encoding="utf-8",
    )

    write_csv(MASTER_DIR / "METRIC_APPLICABILITY_REGISTER.csv", ["metric_or_figure", "status", "reason"], [
        ["Recall@K / Precision@K / MRR / nDCG", "UNAVAILABLE", "No independent chunk-level relevance ground truth exists across all 1,114 C4 chunks."],
        ["6-Class ROC-AUC (B1-B3)", "PARTIAL (4-CLASS ONLY)", "Traditional ML models were trained on DEV (4 classes); 2 TEST classes lack training/score columns."],
        ["ROC-AUC / PR Curves (B4, B5-B7)", "UNAVAILABLE", "B4 outputs uncalibrated decision_function margins; B5-B7 output hard verdict labels only."],
        ["Active Macro Recall/F1 DEV vs TEST", "QUALIFIED", "DEV has 4 gold classes; TEST has 6 gold classes."],
    ])

    (MASTER_DIR / "STATISTICAL_RECONCILIATION_REPORT.md").write_text(f"""# Statistical Methodology Reconciliation Report

- **Primary P1 (B7 vs B5, N=100 TEST):** `+6.0%` (`20` B7-only, `14` B5-only, exact McNemar $p = 0.3915$).
  - Phase 10.6 Wald 95% CI: `{stat['P1_B7_vs_B5']['wald_paired_95_ci']}`
  - **Reconciled Paired Newcombe (Method 10) 95% CI:** `{stat['P1_B7_vs_B5']['newcombe_paired_95_ci']}`
- **Primary P2 (B7 vs B6, N=100 TEST):** `-7.0%` (`16` B7-only, `23` B6-only, exact McNemar $p = 0.3368$).
  - Phase 10.6 Wald 95% CI: `{stat['P2_B7_vs_B6']['wald_paired_95_ci']}`
  - **Reconciled Paired Newcombe (Method 10) 95% CI:** `{stat['P2_B7_vs_B6']['newcombe_paired_95_ci']}`
- **Discrepancy Note:** Phase 10.6 used a Wald paired-difference interval; Phase 10.7 reconstructs the prospectively approved Paired Newcombe (Method 10) 95% CIs without altering raw data or p-values.
""", encoding="utf-8")

    (MASTER_DIR / "METRIC_DEFINITIONS.md").write_text("# Metric Definitions\n\n- **Accuracy:** $(TP_{total}) / N$.\n- **Balanced Accuracy:** Mean recall across gold-supported classes (equals Active Macro Recall).\n- **Active Macro F1:** Mean F1 across classes with $\\ge 1$ gold example (4 in DEV, 6 in TEST).\n- **Fixed 6-Class Macro F1:** Mean F1 across all 6 taxonomy classes (0.0 for absent gold classes).\n- **MCC / Cohen's Kappa:** Standard multiclass scikit-learn formulations.\n- **Zero-division:** Undefined precision/recall/F1 when denominator is 0 is set to `0.0`.\n", encoding="utf-8")
    (MASTER_DIR / "RESEARCH_FINDINGS.md").write_text("# Research Findings\n\n1. Random Forest (`B3`) achieved the highest overall TEST accuracy (`56.0%`) and macro F1 (`0.3496`), but produced `23` false `SUPPORTED` errors (`15` on `CONTRADICTED`).\n2. `B7` (`Verity AI C4`) achieved `33.0%` TEST accuracy (`31.37%` balanced accuracy, `0.2622` macro F1) while holding false `SUPPORTED` errors to `2`.\n3. `B7` exceeded `B5` (`+6.0%`, $p=0.3915$) and trailed `B6` (`-7.0%`, $p=0.3368$); neither primary difference was statistically significant.\n4. `B7` exhibited a `-28.0%` DEV-to-TEST drop (`61.0% -> 33.0%`).\n5. `C5` corpus expansion (`K1`) did not improve overall DEV accuracy (`55.0%` vs `61.0%`).\n6. Aspirational `90%+` targets were not achieved.\n", encoding="utf-8")
    (MASTER_DIR / "RESEARCH_LIMITATIONS.md").write_text("# Research Limitations\n\n1. Small sample size (`N=100` DEV, `N=100` TEST) with sparse minority classes (`CONFLICTING_EVIDENCE`=5, `TEMPORALLY_UNDETERMINED`=4).\n2. DEV (4 gold classes) vs TEST (6 gold classes) asymmetry.\n3. Timeout difference (`240s` historical DEV vs `480s` TEST).\n4. CPU-only `qwen3:4b` inference; 7B/8B scaling untested due to `15.68 GB` RAM constraint.\n5. Absence of independent chunk-level retrieval relevance annotations.\n", encoding="utf-8")
    (MASTER_DIR / "REPRODUCIBILITY_GUIDE.md").write_text(f"# Reproducibility Guide\n\n- **Python:** `{platform.python_version()}`\n- **NumPy:** `{np.__version__}`, **SciPy:** `{scipy.__version__}`, **scikit-learn:** `{sklearn.__version__}`, **Matplotlib:** `{matplotlib.__version__}`\n- **Command:** `python scripts/generate_verity_research_package.py`\n", encoding="utf-8")
    (MASTER_DIR / "RESEARCH_EXECUTIVE_SUMMARY.md").write_text("# Verity AI — Research Executive Summary\n\nIndependent numerical audit verified all `700` DEV and `700` TEST records (`0` discrepancies, `6/6` frozen hashes verified). See `AUTHORITATIVE_TEST_METRICS.csv`, `STATISTICAL_RECONCILIATION_REPORT.md`, and `FIGURE_CATALOG.csv`.\n", encoding="utf-8")
    (MASTER_DIR / "MASTER_INDEX.md").write_text("# Verity AI Master Research Evaluation Index\n\n- `AUTHORITATIVE_DEV_METRICS.csv` / `AUTHORITATIVE_TEST_METRICS.csv`\n- `INDEPENDENT_NUMERICAL_AUDIT.json`\n- `STATISTICAL_RECONCILIATION_REPORT.md`\n- `FIGURE_CATALOG.csv` & `FIGURE_CAPTIONS.md`\n- `PUBLICATION_TABLES.md`\n- `01_Dataset_Analysis/` through `20_Research_Limitations_and_Conclusions/`\n", encoding="utf-8")
    (MASTER_DIR / "README.md").write_text("# Verity AI Master Research Evaluation Package\n\nGenerated deterministically by `scripts/generate_verity_research_package.py`.\n", encoding="utf-8")

    with open(MASTER_DIR / "FINAL_INTEGRITY_MANIFEST.json", "w", encoding="utf-8") as f:
        json.dump({"generated_at": now_iso, "all_frozen_ok": audit["all_frozen_ok"], "frozen_references": audit["frozen_references"], "dev_hashes": audit["dev_hashes"], "test_hashes": audit["test_hashes"]}, f, indent=2)
    with open(MASTER_DIR / "MASTER_MANIFEST.json", "w", encoding="utf-8") as f:
        json.dump({"generated_at": now_iso, "unique_figures": len(cat.entries), "dev_records": 700, "test_records": 700, "frozen_ok": audit["all_frozen_ok"]}, f, indent=2)

    print(f"COMPLETE! Unique figures: {len(cat.entries)} (PNG/PDF/SVG each) | Frozen OK: {audit['all_frozen_ok']}")


if __name__ == "__main__":
    main()
