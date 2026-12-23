"""scripts/verity_audit_and_stats.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.7: Independent Numerical Audit and Statistical Methodology Reconciliation.
Reconstructs all DEV (700) and TEST (700) metrics directly from raw JSONL files,
verifies frozen hashes, and computes both Wald and Paired Newcombe (Method 10)
95% confidence intervals alongside exact two-sided McNemar p-values and BH-FDR.
Zero live inference.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    matthews_corrcoef,
    roc_auc_score,
)

PROJECT_ROOT = Path("d:/Verity AI")
RESULTS_DIR = PROJECT_ROOT / "data" / "evaluation" / "results"

ALL_SIX_CLASSES = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "CONFLICTING_EVIDENCE",
    "TEMPORALLY_UNDETERMINED",
]

SYSTEM_NAMES = {
    "B1": "Logistic Regression",
    "B2": "Decision Tree",
    "B3": "Random Forest",
    "B4": "Linear SVM",
    "B5": "Standalone Qwen3-4B",
    "B6": "Standard Dense RAG (C4)",
    "B7": "Verity AI C4 (O0)",
}

DEV_FILES = {
    "B1": RESULTS_DIR / "eval_dev_step_10_3_B1_logistic_regression.jsonl",
    "B2": RESULTS_DIR / "eval_dev_step_10_3_B2_decision_tree.jsonl",
    "B3": RESULTS_DIR / "eval_dev_step_10_3_B3_random_forest.jsonl",
    "B4": RESULTS_DIR / "eval_dev_step_10_3_B4_linear_svm.jsonl",
    "B5": RESULTS_DIR / "eval_dev_step_10_3_B5_standalone_qwen3.jsonl",
    "B6": RESULTS_DIR / "eval_dev_step_10_4_1_B6_standard_rag_corrected.jsonl",
    "B7": RESULTS_DIR / "eval_dev_step_10_5_2_O0_c4_reference.jsonl",
}

TEST_FILES = {
    "B1": RESULTS_DIR / "eval_test_step_10_6_B1_logistic_regression.jsonl",
    "B2": RESULTS_DIR / "eval_test_step_10_6_B2_decision_tree.jsonl",
    "B3": RESULTS_DIR / "eval_test_step_10_6_B3_random_forest.jsonl",
    "B4": RESULTS_DIR / "eval_test_step_10_6_B4_linear_svm.jsonl",
    "B5": RESULTS_DIR / "eval_test_step_10_6_B5_standalone_qwen3.jsonl",
    "B6": RESULTS_DIR / "eval_test_step_10_6_B6_standard_rag.jsonl",
    "B7": RESULTS_DIR / "eval_test_step_10_6_B7_verity_ai.jsonl",
}

FROZEN_REFERENCES = {
    "canonical_dev_benchmark": (
        "data/evaluation/benchmark_dataset.jsonl",
        "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2",
    ),
    "derived_acronym_cohort_b": (
        "data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl",
        "a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb",
    ),
    "historical_canonical_a0": (
        "data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl",
        "d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b",
    ),
    "source_registry": (
        "data/sources.csv",
        "355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34",
    ),
    "faiss_index": (
        "data/vector_store/faiss.index",
        "d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0",
    ),
    "chunk_metadata": (
        "data/vector_store/chunks.json",
        "0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd",
    ),
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def get_pred(r: dict[str, Any]) -> str:
    return r.get("predicted_verdict") or r.get("predicted_category") or "EXECUTION_ERROR"


def get_gold(r: dict[str, Any]) -> str:
    return r.get("gold_verdict") or r.get("expected_category") or "UNKNOWN"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (center - half, center + half)


def newcombe_paired_ci(a: int, b: int, c: int, d: int, z: float = 1.959963984540054) -> list[float]:
    """Newcombe (1998) Method 10 paired-proportion 95% confidence interval for p1 - p2.
    Table:
      a = both correct, b = sys1 only correct, c = sys2 only correct, d = both wrong.
      p1 = (a + b) / N, p2 = (a + c) / N.
    """
    n = a + b + c + d
    if n == 0:
        return [0.0, 0.0]
    p1 = (a + b) / n
    p2 = (a + c) / n
    l1, u1 = wilson_ci(a + b, n, z)
    l2, u2 = wilson_ci(a + c, n, z)
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    if denom == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        # Continuity-style correction not applied to phi in standard Method 10 unless needed
        phi = num / math.sqrt(denom)
    dl1 = p1 - l1
    du1 = u1 - p1
    dl2 = p2 - l2
    du2 = u2 - p2
    delta_l = math.sqrt(max(0.0, dl1 * dl1 - 2.0 * phi * dl1 * du2 + du2 * du2))
    delta_u = math.sqrt(max(0.0, du1 * du1 - 2.0 * phi * du1 * dl2 + dl2 * dl2))
    return [round((p1 - p2) - delta_l, 4), round((p1 - p2) + delta_u, 4)]


def wald_paired_ci(b: int, c: int, n: int, z: float = 1.96) -> list[float]:
    diff = (b - c) / n
    se = math.sqrt(max(0.0, b + c - ((b - c) ** 2) / n)) / n
    return [round(diff - z * se, 4), round(diff + z * se, 4)]


def compute_split_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    y_true = [get_gold(r) for r in records]
    y_pred = [get_pred(r) for r in records]
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    acc = correct / n if n else 0.0

    active_classes = [c for c in ALL_SIX_CLASSES if any(yt == c for yt in y_true)]
    per_class = {}
    for cls in ALL_SIX_CLASSES:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp != cls)
        gold_sup = tp + fn
        pred_sup = tp + fp
        prec = tp / pred_sup if pred_sup > 0 else 0.0
        rec = tp / gold_sup if gold_sup > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else None
        fpr = fp / (fp + tn) if (fp + tn) > 0 else None
        fnr = fn / (fn + tp) if (fn + tp) > 0 else None
        per_class[cls] = {
            "gold_support": gold_sup,
            "predicted_support": pred_sup,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "specificity": round(spec, 4) if spec is not None else None,
            "fpr": round(fpr, 4) if fpr is not None else None,
            "fnr": round(fnr, 4) if fnr is not None else None,
        }

    active_prec = sum(per_class[c]["precision"] for c in active_classes) / len(active_classes)
    active_rec = sum(per_class[c]["recall"] for c in active_classes) / len(active_classes)
    active_f1 = sum(per_class[c]["f1"] for c in active_classes) / len(active_classes)

    fixed6_prec = sum(per_class[c]["precision"] for c in ALL_SIX_CLASSES) / len(ALL_SIX_CLASSES)
    fixed6_rec = sum(per_class[c]["recall"] for c in ALL_SIX_CLASSES) / len(ALL_SIX_CLASSES)
    fixed6_f1 = sum(per_class[c]["f1"] for c in ALL_SIX_CLASSES) / len(ALL_SIX_CLASSES)

    w_prec = sum(per_class[c]["precision"] * per_class[c]["gold_support"] for c in active_classes) / n
    w_rec = sum(per_class[c]["recall"] * per_class[c]["gold_support"] for c in active_classes) / n
    w_f1 = sum(per_class[c]["f1"] * per_class[c]["gold_support"] for c in active_classes) / n

    cm = {g: {p: 0 for p in ALL_SIX_CLASSES} for g in ALL_SIX_CLASSES}
    for yt, yp in zip(y_true, y_pred):
        if yt in cm and yp in cm[yt]:
            cm[yt][yp] += 1

    by_scheme = defaultdict(list)
    for r in records:
        by_scheme[r["scheme"]].append(r)
    scheme_metrics = {
        sch: {
            "total": len(rows),
            "correct": sum(1 for r in rows if get_pred(r) == get_gold(r)),
            "accuracy": round(sum(1 for r in rows if get_pred(r) == get_gold(r)) / len(rows), 4),
            "false_supported": sum(1 for r in rows if get_pred(r) == "SUPPORTED" and get_gold(r) != "SUPPORTED"),
        }
        for sch, rows in sorted(by_scheme.items())
    }

    non_sup = sum(1 for yt in y_true if yt != "SUPPORTED")
    con_sup = sum(1 for yt in y_true if yt == "CONTRADICTED")
    pred_sup_cnt = sum(1 for yp in y_pred if yp == "SUPPORTED")
    false_sup_total = sum(1 for yt, yp in zip(y_true, y_pred) if yp == "SUPPORTED" and yt != "SUPPORTED")
    false_sup_con = sum(1 for yt, yp in zip(y_true, y_pred) if yp == "SUPPORTED" and yt == "CONTRADICTED")

    return {
        "n_cases": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "error_rate": round(1.0 - acc, 4),
        "balanced_accuracy": round(active_rec, 4),
        "active_classes_count": len(active_classes),
        "active_macro_precision": round(active_prec, 4),
        "active_macro_recall": round(active_rec, 4),
        "active_macro_f1": round(active_f1, 4),
        "fixed_six_class_macro_precision": round(fixed6_prec, 4),
        "fixed_six_class_macro_recall": round(fixed6_rec, 4),
        "fixed_six_class_macro_f1": round(fixed6_f1, 4),
        "weighted_precision": round(w_prec, 4),
        "weighted_recall": round(w_rec, 4),
        "weighted_f1": round(w_f1, 4),
        "micro_precision": round(acc, 4),
        "micro_recall": round(acc, 4),
        "micro_f1": round(acc, 4),
        "matthews_corrcoef": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "cohens_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "false_supported_total": false_sup_total,
        "false_supported_on_contradicted": false_sup_con,
        "false_affirmation_rate_non_supported": round(false_sup_total / non_sup, 4) if non_sup else None,
        "false_affirmation_rate_among_predicted_supported": round(false_sup_total / pred_sup_cnt, 4) if pred_sup_cnt else None,
        "false_affirmation_rate_among_contradicted": round(false_sup_con / con_sup, 4) if con_sup else None,
        "false_conflicting_evidence": sum(1 for yt, yp in zip(y_true, y_pred) if yp == "CONFLICTING_EVIDENCE" and yt != "CONFLICTING_EVIDENCE"),
        "abstention_insufficient_count": sum(1 for yp in y_pred if yp == "INSUFFICIENT_EVIDENCE"),
        "execution_failures": sum(1 for r in records if r.get("execution_status") != "SUCCESS"),
        "confusion_matrix": cm,
        "per_class": per_class,
        "per_scheme": scheme_metrics,
    }


def run_independent_audit() -> dict[str, Any]:
    frozen_status = {}
    all_frozen_ok = True
    for k, (rel, exp) in FROZEN_REFERENCES.items():
        act = sha256_file(PROJECT_ROOT / rel)
        ok = act == exp
        if not ok:
            all_frozen_ok = False
        frozen_status[k] = {"path": rel, "expected": exp, "actual": act, "match": ok}

    dev_raw = {sid: load_jsonl(p) for sid, p in DEV_FILES.items()}
    test_raw = {sid: load_jsonl(p) for sid, p in TEST_FILES.items()}

    dev_hashes = {sid: {"path": str(p.relative_to(PROJECT_ROOT)), "sha256": sha256_file(p), "count": len(dev_raw[sid])} for sid, p in DEV_FILES.items()}
    test_hashes = {sid: {"path": str(p.relative_to(PROJECT_ROOT)), "sha256": sha256_file(p), "count": len(test_raw[sid])} for sid, p in TEST_FILES.items()}

    # Alignment checks
    dev_ids_ref = {r["case_id"]: get_gold(r) for r in dev_raw["B7"]}
    test_ids_ref = {r["case_id"]: get_gold(r) for r in test_raw["B7"]}
    for sid in SYSTEM_NAMES:
        assert len(dev_raw[sid]) == 100, f"DEV count mismatch for {sid}"
        assert len(test_raw[sid]) == 100, f"TEST count mismatch for {sid}"
        assert {r["case_id"]: get_gold(r) for r in dev_raw[sid]} == dev_ids_ref, f"DEV alignment mismatch for {sid}"
        assert {r["case_id"]: get_gold(r) for r in test_raw[sid]} == test_ids_ref, f"TEST alignment mismatch for {sid}"

    dev_metrics = {sid: compute_split_metrics(dev_raw[sid]) for sid in SYSTEM_NAMES}
    test_metrics = {sid: compute_split_metrics(test_raw[sid]) for sid in SYSTEM_NAMES}

    # Statistical reconciliation (TEST: P1=B7 vs B5, P2=B7 vs B6, Secondary=B7 vs B1..B4)
    def paired_test(sys1: list[dict[str, Any]], sys2: list[dict[str, Any]]) -> dict[str, Any]:
        m1 = {r["case_id"]: get_pred(r) == get_gold(r) for r in sys1}
        m2 = {r["case_id"]: get_pred(r) == get_gold(r) for r in sys2}
        a = sum(1 for k in m1 if m1[k] and m2[k])
        b = sum(1 for k in m1 if m1[k] and not m2[k])
        c = sum(1 for k in m1 if not m1[k] and m2[k])
        d = sum(1 for k in m1 if not m1[k] and not m2[k])
        n = a + b + c + d
        p_val = float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue) if (b + c) > 0 else 1.0
        return {
            "both_correct": a,
            "sys1_only_correct": b,
            "sys2_only_correct": c,
            "both_incorrect": d,
            "paired_accuracy_diff": round((b - c) / n, 4),
            "mcnemar_exact_two_sided_p": round(p_val, 4),
            "newcombe_paired_95_ci": newcombe_paired_ci(a, b, c, d),
            "wald_paired_95_ci": wald_paired_ci(b, c, n),
        }

    p1 = paired_test(test_raw["B7"], test_raw["B5"])
    p2 = paired_test(test_raw["B7"], test_raw["B6"])
    sec = {sid: paired_test(test_raw["B7"], test_raw[sid]) for sid in ["B1", "B2", "B3", "B4"]}
    sorted_sec = sorted(sec.items(), key=lambda kv: kv[1]["mcnemar_exact_two_sided_p"])
    prev_bh = 1.0
    for rev_i, (sid, res) in enumerate(reversed(sorted_sec)):
        rank = len(sorted_sec) - rev_i
        bh = min(prev_bh, res["mcnemar_exact_two_sided_p"] * len(sorted_sec) / rank)
        prev_bh = bh
        sec[sid]["bh_adjusted_p"] = round(bh, 4)

    return {
        "all_frozen_ok": all_frozen_ok,
        "frozen_references": frozen_status,
        "dev_hashes": dev_hashes,
        "test_hashes": test_hashes,
        "dev_total_records": sum(len(v) for v in dev_raw.values()),
        "test_total_records": sum(len(v) for v in test_raw.values()),
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
        "statistical_reconciliation": {"P1_B7_vs_B5": p1, "P2_B7_vs_B6": p2, "secondary_bh_fdr": sec},
        "dev_raw": dev_raw,
        "test_raw": test_raw,
    }


if __name__ == "__main__":
    out = run_independent_audit()
    print("Frozen OK:", out["all_frozen_ok"])
    print("DEV records:", out["dev_total_records"], "| TEST records:", out["test_total_records"])
    print("P1 (B7 vs B5):", out["statistical_reconciliation"]["P1_B7_vs_B5"])
    print("P2 (B7 vs B6):", out["statistical_reconciliation"]["P2_B7_vs_B6"])
