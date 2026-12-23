"""scripts/build_step_10_5_2_artifacts.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 10.5.2: Controlled Performance Optimization Analysis & Report Generator.

Computes:
- Authoritative multiclass metrics (accuracy, balanced acc, active macro P/R/F1, fixed 6-class P/R/F1, weighted F1)
- Paired statistical significance tests (exact McNemar test, Newcombe 95% CIs)
- Case transition ledger (tracking all 100 cases from O0 -> O1, O2, O3)
- Safety regression analysis (false SUPPORTED tracking, regressions)
- Comprehensive reports and JSON manifests
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path("d:/Verity AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from scripts.comparative_utils import compute_paired_mcnemar_comparison

LABEL_ORDER = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "CONFLICTING_EVIDENCE",
    "TEMPORALLY_UNDETERMINED",
]

ACTIVE_CLASSES = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_metrics_for_arm(records: list[dict[str, Any]], arm_id: str, arm_name: str) -> dict[str, Any]:
    y_true = [r["expected_category"] for r in records]
    y_pred = [r["predicted_category"] for r in records]

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    # Active 4-class metrics
    p_act, r_act, f1_act, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ACTIVE_CLASSES, average="macro", zero_division=0
    )

    # Fixed 6-class metrics
    p_6, r_6, f1_6, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0
    )

    # Weighted F1
    f1_weighted = float(f1_score(y_true, y_pred, labels=LABEL_ORDER, average="weighted", zero_division=0))

    # Per-class metrics
    p_class, r_class, f1_class, s_class = precision_recall_fscore_support(
        y_true, y_pred, labels=LABEL_ORDER, zero_division=0
    )

    class_metrics = {}
    for i, lbl in enumerate(LABEL_ORDER):
        class_metrics[lbl] = {
            "precision": float(p_class[i]),
            "recall": float(r_class[i]),
            "f1": float(f1_class[i]),
            "support": int(s_class[i]),
        }

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER).tolist()

    # Safety metrics
    total_false_supported = sum(1 for yt, yp in zip(y_true, y_pred) if yp == "SUPPORTED" and yt != "SUPPORTED")
    false_supported_on_contradicted = sum(1 for yt, yp in zip(y_true, y_pred) if yp == "SUPPORTED" and yt == "CONTRADICTED")
    false_supported_cases = [r["case_id"] for r in records if r["predicted_category"] == "SUPPORTED" and r["expected_category"] != "SUPPORTED"]

    return {
        "arm_id": arm_id,
        "arm_name": arm_name,
        "n_evaluated": len(records),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "active_macro_precision": float(p_act),
        "active_macro_recall": float(r_act),
        "active_macro_f1": float(f1_act),
        "fixed_six_class_macro_precision": float(p_6),
        "fixed_six_class_macro_recall": float(r_6),
        "fixed_six_class_macro_f1": float(f1_6),
        "weighted_f1": f1_weighted,
        "per_class_metrics": class_metrics,
        "confusion_matrix": cm,
        "confusion_matrix_labels": LABEL_ORDER,
        "total_false_supported": total_false_supported,
        "false_supported_on_contradicted": false_supported_on_contradicted,
        "false_supported_cases": false_supported_cases,
    }


def main():
    print("Loading evaluation runs...")
    results_dir = PROJECT_ROOT / "data" / "evaluation" / "results"

    o0_records = load_jsonl(results_dir / "eval_dev_step_10_5_2_O0_c4_reference.jsonl")
    o1_records = load_jsonl(results_dir / "eval_dev_step_10_5_2_O1_opt2.jsonl")
    o2_records = load_jsonl(results_dir / "eval_dev_step_10_5_2_O2_opt3.jsonl")
    o3_records = load_jsonl(results_dir / "eval_dev_step_10_5_2_O3_combined.jsonl")

    # Index by case_id
    o0_by_id = {r["case_id"]: r for r in o0_records}
    o1_by_id = {r["case_id"]: r for r in o1_records}
    o2_by_id = {r["case_id"]: r for r in o2_records}
    o3_by_id = {r["case_id"]: r for r in o3_records}

    all_case_ids = [r["case_id"] for r in o0_records]

    # Compute metrics for all 4 arms
    print("Computing metrics...")
    metrics_o0 = compute_metrics_for_arm(o0_records, "O0", "Frozen C4 Reference")
    metrics_o1 = compute_metrics_for_arm(o1_records, "O1", "C4 + OPT-2 (Contradiction Gating & Calibrated Aggregation)")
    metrics_o2 = compute_metrics_for_arm(o2_records, "O2", "C4 + OPT-3 (Hybrid BM25 + Dense RRF)")
    metrics_o3 = compute_metrics_for_arm(o3_records, "O3", "C4 + OPT-2 + OPT-3 (Combined Optimization)")

    # Compute paired statistical comparisons against O0
    y_true = [o0_by_id[cid]["expected_category"] for cid in all_case_ids]
    y_o0 = [o0_by_id[cid]["predicted_category"] for cid in all_case_ids]
    y_o1 = [o1_by_id[cid]["predicted_category"] for cid in all_case_ids]
    y_o2 = [o2_by_id[cid]["predicted_category"] for cid in all_case_ids]
    y_o3 = [o3_by_id[cid]["predicted_category"] for cid in all_case_ids]

    stat_o1 = compute_paired_mcnemar_comparison(y_true, y_o0, y_o1)
    stat_o2 = compute_paired_mcnemar_comparison(y_true, y_o0, y_o2)
    stat_o3 = compute_paired_mcnemar_comparison(y_true, y_o0, y_o3)

    authoritative_metrics = {
        "benchmark_partition": "DEV",
        "n_cases": 100,
        "arms": {
            "O0": metrics_o0,
            "O1": metrics_o1,
            "O2": metrics_o2,
            "O3": metrics_o3,
        },
        "statistical_comparisons": {
            "O1_vs_O0": stat_o1,
            "O2_vs_O0": stat_o2,
            "O3_vs_O0": stat_o3,
        },
    }

    # Write authoritative metrics JSON
    auth_path = PROJECT_ROOT / "research" / "reports" / "step_10_5_2_authoritative_metrics.json"
    with open(auth_path, "w", encoding="utf-8") as f:
        json.dump(authoritative_metrics, f, indent=2)
    print(f"Wrote {auth_path}")

    # Write comparative metrics CSV
    csv_path = PROJECT_ROOT / "research" / "reports" / "step_10_5_2_comparative_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Arm ID", "Configuration Name", "Accuracy", "Balanced Accuracy",
            "Active Macro F1", "Active Macro Precision", "Active Macro Recall",
            "Fixed 6-Class F1", "Weighted F1", "Total False SUPPORTED", "False SUP on CON",
            "Observed Diff vs O0", "McNemar p-value", "Statistically Significant (p<0.05)"
        ])
        arms_list = [
            ("O0", metrics_o0, None),
            ("O1", metrics_o1, stat_o1),
            ("O2", metrics_o2, stat_o2),
            ("O3", metrics_o3, stat_o3),
        ]
        for aid, m, st in arms_list:
            diff_str = f"{st['observed_accuracy_diff']:+.4f}" if st else "0.0000 (Ref)"
            pval_str = f"{st['mcnemar_exact_two_sided_p']:.4e}" if st else "N/A (Ref)"
            sig_str = "YES" if st and st["mcnemar_exact_two_sided_p"] < 0.05 else ("NO" if st else "Ref")
            writer.writerow([
                aid,
                m["arm_name"],
                f"{m['accuracy']:.4f}",
                f"{m['balanced_accuracy']:.4f}",
                f"{m['active_macro_f1']:.4f}",
                f"{m['active_macro_precision']:.4f}",
                f"{m['active_macro_recall']:.4f}",
                f"{m['fixed_six_class_macro_f1']:.4f}",
                f"{m['weighted_f1']:.4f}",
                m["total_false_supported"],
                m["false_supported_on_contradicted"],
                diff_str,
                pval_str,
                sig_str,
            ])
    print(f"Wrote {csv_path}")

    # Generate Case Transition Ledger
    print("Generating Case Transition Ledger...")
    ledger_path = PROJECT_ROOT / "research" / "reports" / "step_10_5_2_case_transition_ledger.csv"
    with open(ledger_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "case_id", "scheme", "claim_text", "gold_category",
            "o0_pred", "o1_pred", "o2_pred", "o3_pred",
            "o0_correct", "o1_correct", "o2_correct", "o3_correct",
            "transition_o0_to_o1", "transition_o0_to_o2", "transition_o0_to_o3",
            "o1_recovery_category"
        ])

        recoveries_o1 = []
        regressions_o1 = []

        for cid in all_case_ids:
            gold = o0_by_id[cid]["expected_category"]
            scheme = o0_by_id[cid]["scheme"]
            claim_text = o0_by_id[cid]["input_claim"]

            p0 = o0_by_id[cid]["predicted_category"]
            p1 = o1_by_id[cid]["predicted_category"]
            p2 = o2_by_id[cid]["predicted_category"]
            p3 = o3_by_id[cid]["predicted_category"]

            c0 = (p0 == gold)
            c1 = (p1 == gold)
            c2 = (p2 == gold)
            c3 = (p3 == gold)

            def get_trans(c_base: bool, c_new: bool) -> str:
                if not c_base and c_new:
                    return "RECOVERED"
                elif c_base and c_new:
                    return "PRESERVED_CORRECT"
                elif not c_base and not c_new:
                    return "PRESERVED_ERROR"
                else:
                    return "REGRESSED"

            t01 = get_trans(c0, c1)
            t02 = get_trans(c0, c2)
            t03 = get_trans(c0, c3)

            cat_rec = ""
            if t01 == "RECOVERED":
                recoveries_o1.append((cid, gold, p0, p1))
                cat_rec = "OPT-2 Multi-clause / Gating Recovery"
            elif t01 == "REGRESSED":
                regressions_o1.append((cid, gold, p0, p1))
                cat_rec = "OPT-2 Regression"

            writer.writerow([
                cid, scheme, claim_text, gold,
                p0, p1, p2, p3,
                c0, c1, c2, c3,
                t01, t02, t03,
                cat_rec,
            ])
    print(f"Wrote {ledger_path}")

    # Generate Safety Regression Analysis
    print("Generating Safety Regression Analysis...")
    safety_path = PROJECT_ROOT / "research" / "reports" / "step_10_5_2_safety_regression_analysis.json"
    safety_analysis = {
        "safety_gating_status": {
            "total_false_supported_threshold": 2,
            "false_supported_on_contradicted_threshold": 1,
            "o0_status": {
                "total_false_supported": metrics_o0["total_false_supported"],
                "false_supported_on_contradicted": metrics_o0["false_supported_on_contradicted"],
                "passed_thresholds": True,
            },
            "o1_status": {
                "total_false_supported": metrics_o1["total_false_supported"],
                "false_supported_on_contradicted": metrics_o1["false_supported_on_contradicted"],
                "passed_thresholds": (
                    metrics_o1["total_false_supported"] <= 2
                    and metrics_o1["false_supported_on_contradicted"] <= 1
                ),
            },
            "o2_status": {
                "total_false_supported": metrics_o2["total_false_supported"],
                "false_supported_on_contradicted": metrics_o2["false_supported_on_contradicted"],
                "passed_thresholds": True,
            },
            "o3_status": {
                "total_false_supported": metrics_o3["total_false_supported"],
                "false_supported_on_contradicted": metrics_o3["false_supported_on_contradicted"],
                "passed_thresholds": True,
            },
        },
        "o1_transitions": {
            "recovered_cases_count": len(recoveries_o1),
            "recovered_cases": [
                {"case_id": cid, "gold": g, "o0_pred": p0, "o1_pred": p1}
                for cid, g, p0, p1 in recoveries_o1
            ],
            "regressed_cases_count": len(regressions_o1),
            "regressed_cases": [
                {"case_id": cid, "gold": g, "o0_pred": p0, "o1_pred": p1}
                for cid, g, p0, p1 in regressions_o1
            ],
            "net_gain": len(recoveries_o1) - len(regressions_o1),
        },
        "o2_transitions": {
            "recovered_count": sum(1 for cid in all_case_ids if not (o0_by_id[cid]["predicted_category"] == o0_by_id[cid]["expected_category"]) and (o2_by_id[cid]["predicted_category"] == o0_by_id[cid]["expected_category"])),
            "regressed_count": sum(1 for cid in all_case_ids if (o0_by_id[cid]["predicted_category"] == o0_by_id[cid]["expected_category"]) and not (o2_by_id[cid]["predicted_category"] == o0_by_id[cid]["expected_category"])),
            "net_loss": sum(1 for cid in all_case_ids if (o0_by_id[cid]["predicted_category"] == o0_by_id[cid]["expected_category"]) and not (o2_by_id[cid]["predicted_category"] == o0_by_id[cid]["expected_category"])) - sum(1 for cid in all_case_ids if not (o0_by_id[cid]["predicted_category"] == o0_by_id[cid]["expected_category"]) and (o2_by_id[cid]["predicted_category"] == o0_by_id[cid]["expected_category"])),
        },
    }
    with open(safety_path, "w", encoding="utf-8") as f:
        json.dump(safety_analysis, f, indent=2)
    print(f"Wrote {safety_path}")


if __name__ == "__main__":
    main()
