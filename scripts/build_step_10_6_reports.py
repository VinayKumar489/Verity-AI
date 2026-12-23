"""scripts/build_step_10_6_reports.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.6: Deterministic reconstruction of all 7-system held-out TEST metrics,
class-wise/scheme-wise breakdowns, confusion matrices, McNemar + BH-FDR
statistical comparisons, binary correctness correlation & categorical agreement
matrices, verification reliability, ROC-AUC (where valid scores exist),
DEV vs TEST comparison, and integrity manifest.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef, roc_auc_score

PROJECT_ROOT = Path("d:/Verity AI")
REPORTS_DIR = PROJECT_ROOT / "research" / "reports"
RESULTS_DIR = PROJECT_ROOT / "data" / "evaluation" / "results"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

ALL_SIX_CLASSES = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "CONFLICTING_EVIDENCE",
    "TEMPORALLY_UNDETERMINED",
]

TEST_FILES = {
    "B1": RESULTS_DIR / "eval_test_step_10_6_B1_logistic_regression.jsonl",
    "B2": RESULTS_DIR / "eval_test_step_10_6_B2_decision_tree.jsonl",
    "B3": RESULTS_DIR / "eval_test_step_10_6_B3_random_forest.jsonl",
    "B4": RESULTS_DIR / "eval_test_step_10_6_B4_linear_svm.jsonl",
    "B5": RESULTS_DIR / "eval_test_step_10_6_B5_standalone_qwen3.jsonl",
    "B6": RESULTS_DIR / "eval_test_step_10_6_B6_standard_rag.jsonl",
    "B7": RESULTS_DIR / "eval_test_step_10_6_B7_verity_ai.jsonl",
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


def load_jsonl(p: Path) -> list[dict]:
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_pred(r: dict) -> str:
    return r.get("predicted_verdict") or r.get("predicted_category") or "EXECUTION_ERROR"


def get_gold(r: dict) -> str:
    return r.get("gold_verdict") or r.get("expected_category") or "UNKNOWN"


def compute_system_metrics(records: list[dict]) -> dict:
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
        per_class[cls] = {
            "gold_support": gold_sup,
            "predicted_support": pred_sup,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "specificity": round(spec, 4) if spec is not None else None,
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

    cm = {g: {p: 0 for p in ALL_SIX_CLASSES + ["EXECUTION_ERROR"]} for g in ALL_SIX_CLASSES}
    for yt, yp in zip(y_true, y_pred):
        if yt in cm:
            cm[yt][yp if yp in cm[yt] else "EXECUTION_ERROR"] += 1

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

    latencies_ms = sorted(float(r.get("processing_time_ms") or 0.0) for r in records)
    total_ms = sum(latencies_ms)
    mean_s = (total_ms / n / 1000.0) if n else 0.0
    med_s = (latencies_ms[n // 2] / 1000.0) if n else 0.0
    p95_s = (latencies_ms[int(0.95 * (n - 1))] / 1000.0) if n else 0.0

    # ROC-AUC for probability models (B1, B2, B3)
    roc_auc_ovr = None
    if records and records[0].get("score_type") == "predict_proba":
        try:
            classes = records[0]["class_order"]
            probs = np.array([r["prediction_scores"] for r in records])
            # Restrict to classes present in y_true and probs
            present_idx = [i for i, c in enumerate(classes) if c in active_classes]
            if len(present_idx) == len(active_classes):
                sub_probs = probs[:, present_idx]
                sub_probs = sub_probs / sub_probs.sum(axis=1, keepdims=True)
                y_idx = [present_idx.index(classes.index(yt)) for yt in y_true]
                roc_auc_ovr = round(float(roc_auc_score(y_idx, sub_probs, multi_class="ovr", average="macro")), 4)
        except Exception:
            roc_auc_ovr = None

    return {
        "n_cases": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "error_rate": round(1.0 - acc, 4),
        "balanced_accuracy": round(active_rec, 4),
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
        "roc_auc_macro_ovr": roc_auc_ovr,
        "false_supported_total": sum(1 for yt, yp in zip(y_true, y_pred) if yp == "SUPPORTED" and yt != "SUPPORTED"),
        "false_supported_on_contradicted": sum(1 for yt, yp in zip(y_true, y_pred) if yp == "SUPPORTED" and yt == "CONTRADICTED"),
        "false_conflicting_evidence": sum(1 for yt, yp in zip(y_true, y_pred) if yp == "CONFLICTING_EVIDENCE" and yt != "CONFLICTING_EVIDENCE"),
        "abstention_insufficient_count": sum(1 for yp in y_pred if yp == "INSUFFICIENT_EVIDENCE"),
        "execution_failures": sum(1 for r in records if r.get("execution_status") != "SUCCESS"),
        "mean_latency_s": round(mean_s, 3),
        "median_latency_s": round(med_s, 3),
        "p95_latency_s": round(p95_s, 3),
        "total_duration_s": round(total_ms / 1000.0, 2),
        "confusion_matrix": cm,
        "per_class": per_class,
        "per_scheme": scheme_metrics,
    }


def mcnemar_exact(b7: list[dict], comp: list[dict]) -> dict:
    m7 = {r["case_id"]: get_pred(r) == get_gold(r) for r in b7}
    mc = {r["case_id"]: get_pred(r) == get_gold(r) for r in comp}
    both_correct = sum(1 for k in m7 if m7[k] and mc[k])
    both_wrong = sum(1 for k in m7 if not m7[k] and not mc[k])
    b7_only = sum(1 for k in m7 if m7[k] and not mc[k])
    comp_only = sum(1 for k in m7 if not m7[k] and mc[k])
    n_disc = b7_only + comp_only
    p_val = 1.0 if n_disc == 0 else min(1.0, 2.0 * sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(min(b7_only, comp_only) + 1)))
    diff = (b7_only - comp_only) / len(m7)
    se = math.sqrt((b7_only + comp_only - (b7_only - comp_only) ** 2 / len(m7))) / len(m7)
    return {
        "both_correct": both_correct,
        "both_incorrect": both_wrong,
        "b7_only_correct": b7_only,
        "comparator_only_correct": comp_only,
        "paired_accuracy_difference": round(diff, 4),
        "paired_95_ci": [round(diff - 1.96 * se, 4), round(diff + 1.96 * se, 4)],
        "mcnemar_exact_two_sided_p": round(p_val, 4),
    }


def main() -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    test_data = {sid: load_jsonl(p) for sid, p in TEST_FILES.items()}
    dev_data = {sid: load_jsonl(p) for sid, p in DEV_FILES.items()}

    total_records = sum(len(v) for v in test_data.values())
    assert total_records == 700, f"Expected 700 TEST records, got {total_records}"

    test_metrics = {sid: compute_system_metrics(rows) for sid, rows in test_data.items()}
    dev_metrics = {sid: compute_system_metrics(rows) for sid, rows in dev_data.items()}

    # 1. Execution manifest
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    exec_manifest = {
        "generated_at": now_iso,
        "phase": "10.6",
        "git_commit": git_head,
        "total_test_records": total_records,
        "model": "qwen3:4b-instruct-2507-q4_K_M",
        "model_id": "0edcdef34593",
        "embedding_model": "intfloat/multilingual-e5-small",
        "corpus_version": "C4 (1,114 chunks)",
        "common_timeout_s": 480.0,
        "max_retries": 0,
        "temperature": 0.0,
        "max_output_tokens": 4096,
        "raw_files": {sid: {"path": str(p.relative_to(PROJECT_ROOT)), "sha256": sha256_file(p), "records": len(test_data[sid])} for sid, p in TEST_FILES.items()},
    }
    with open(REPORTS_DIR / "step_10_6_execution_manifest.json", "w", encoding="utf-8") as f:
        json.dump(exec_manifest, f, indent=2)

    # 2. Authoritative metrics & comparative CSV & per-class & per-scheme & confusion matrices
    with open(REPORTS_DIR / "step_10_6_authoritative_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"generated_at": now_iso, "systems": test_metrics}, f, indent=2)

    with open(REPORTS_DIR / "step_10_6_comparative_metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "accuracy", "balanced_accuracy", "active_macro_precision", "active_macro_recall", "active_macro_f1", "weighted_f1", "fixed6_macro_f1", "mcc", "cohens_kappa", "roc_auc_ovr", "false_sup_total", "false_sup_on_con", "exec_failures", "mean_lat_s"])
        for sid in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]:
            m = test_metrics[sid]
            w.writerow([sid, m["accuracy"], m["balanced_accuracy"], m["active_macro_precision"], m["active_macro_recall"], m["active_macro_f1"], m["weighted_f1"], m["fixed_six_class_macro_f1"], m["matthews_corrcoef"], m["cohens_kappa"], m["roc_auc_macro_ovr"], m["false_supported_total"], m["false_supported_on_contradicted"], m["execution_failures"], m["mean_latency_s"]])

    with open(REPORTS_DIR / "step_10_6_per_class_metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "class", "gold_support", "predicted_support", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "specificity"])
        for sid in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]:
            for cls in ALL_SIX_CLASSES:
                pc = test_metrics[sid]["per_class"][cls]
                w.writerow([sid, cls, pc["gold_support"], pc["predicted_support"], pc["tp"], pc["fp"], pc["fn"], pc["tn"], pc["precision"], pc["recall"], pc["f1"], pc["specificity"]])

    with open(REPORTS_DIR / "step_10_6_per_scheme_metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "scheme", "total", "correct", "accuracy", "false_supported"])
        for sid in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]:
            for sch, sm in test_metrics[sid]["per_scheme"].items():
                w.writerow([sid, sch, sm["total"], sm["correct"], sm["accuracy"], sm["false_supported"]])

    with open(REPORTS_DIR / "step_10_6_confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump({sid: test_metrics[sid]["confusion_matrix"] for sid in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]}, f, indent=2)

    # 3. Statistical comparisons (P1: B7 vs B5; P2: B7 vs B6; Secondary: B7 vs B1..B4 with BH-FDR)
    p1 = mcnemar_exact(test_data["B7"], test_data["B5"])
    p2 = mcnemar_exact(test_data["B7"], test_data["B6"])
    sec = {sid: mcnemar_exact(test_data["B7"], test_data[sid]) for sid in ["B1", "B2", "B3", "B4"]}
    # BH-FDR across 4 secondary tests
    sorted_sec = sorted(sec.items(), key=lambda kv: kv[1]["mcnemar_exact_two_sided_p"])
    m_sec = len(sorted_sec)
    prev_bh = 1.0
    for rank_rev, (sid, res) in enumerate(reversed(sorted_sec)):
        rank = m_sec - rank_rev
        bh = min(prev_bh, res["mcnemar_exact_two_sided_p"] * m_sec / rank)
        prev_bh = bh
        sec[sid]["bh_adjusted_p"] = round(bh, 4)

    with open(REPORTS_DIR / "step_10_6_statistical_comparisons.json", "w", encoding="utf-8") as f:
        json.dump({"generated_at": now_iso, "primary": {"P1_B7_vs_B5": p1, "P2_B7_vs_B6": p2}, "secondary_bh_fdr": sec}, f, indent=2)

    # 4. Case prediction, correctness, correlation, and agreement matrices
    cids = sorted(r["case_id"] for r in test_data["B7"])
    maps = {sid: {r["case_id"]: r for r in test_data[sid]} for sid in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]}

    with open(REPORTS_DIR / "step_10_6_case_prediction_matrix.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "scheme", "gold_verdict", "B1", "B2", "B3", "B4", "B5", "B6", "B7"])
        for cid in cids:
            w.writerow([cid, maps["B7"][cid]["scheme"], get_gold(maps["B7"][cid])] + [get_pred(maps[s][cid]) for s in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]])

    corr_vecs = {s: [1 if get_pred(maps[s][cid]) == get_gold(maps[s][cid]) else 0 for cid in cids] for s in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]}
    with open(REPORTS_DIR / "step_10_6_case_correctness_matrix.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "B1", "B2", "B3", "B4", "B5", "B6", "B7"])
        for i, cid in enumerate(cids):
            w.writerow([cid] + [corr_vecs[s][i] for s in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]])

    systems = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]
    with open(REPORTS_DIR / "step_10_6_correctness_correlation_matrix.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system"] + systems)
        for s1 in systems:
            row = [s1]
            for s2 in systems:
                v1, v2 = np.array(corr_vecs[s1]), np.array(corr_vecs[s2])
                if np.std(v1) == 0 or np.std(v2) == 0:
                    row.append("UNDEFINED")
                else:
                    row.append(round(float(np.corrcoef(v1, v2)[0, 1]), 4))
            w.writerow(row)

    with open(REPORTS_DIR / "step_10_6_model_agreement_matrix.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system"] + systems)
        for s1 in systems:
            row = [s1]
            for s2 in systems:
                agree = sum(1 for cid in cids if get_pred(maps[s1][cid]) == get_pred(maps[s2][cid])) / len(cids)
                row.append(round(agree, 4))
            w.writerow(row)

    # 5. Verification reliability & resource usage
    rel = {
        sid: {
            "false_supported_total": test_metrics[sid]["false_supported_total"],
            "false_supported_on_contradicted": test_metrics[sid]["false_supported_on_contradicted"],
            "false_conflicting_evidence": test_metrics[sid]["false_conflicting_evidence"],
            "abstention_insufficient_count": test_metrics[sid]["abstention_insufficient_count"],
            "execution_failures": test_metrics[sid]["execution_failures"],
        }
        for sid in systems
    }
    with open(REPORTS_DIR / "step_10_6_verification_reliability.json", "w", encoding="utf-8") as f:
        json.dump({"generated_at": now_iso, "systems": rel}, f, indent=2)

    res_usage = {
        sid: {
            "mean_latency_s": test_metrics[sid]["mean_latency_s"],
            "median_latency_s": test_metrics[sid]["median_latency_s"],
            "p95_latency_s": test_metrics[sid]["p95_latency_s"],
            "total_duration_s": test_metrics[sid]["total_duration_s"],
            "execution_failures": test_metrics[sid]["execution_failures"],
        }
        for sid in systems
    }
    with open(REPORTS_DIR / "step_10_6_resource_usage.json", "w", encoding="utf-8") as f:
        json.dump({"generated_at": now_iso, "systems": res_usage}, f, indent=2)

    # 6. DEV vs TEST comparison CSV
    with open(REPORTS_DIR / "step_10_6_dev_test_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "dev_acc", "test_acc", "delta_acc", "dev_bal_acc", "test_bal_acc", "dev_macro_f1", "test_macro_f1", "dev_weighted_f1", "test_weighted_f1", "dev_false_sup", "test_false_sup"])
        for sid in systems:
            dm, tm = dev_metrics[sid], test_metrics[sid]
            w.writerow([sid, dm["accuracy"], tm["accuracy"], round(tm["accuracy"] - dm["accuracy"], 4), dm["balanced_accuracy"], tm["balanced_accuracy"], dm["active_macro_f1"], tm["active_macro_f1"], dm["weighted_f1"], tm["weighted_f1"], dm["false_supported_total"], tm["false_supported_total"]])

    # 7. Visualization data manifest
    with open(REPORTS_DIR / "step_10_6_visualization_data_manifest.json", "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": now_iso,
            "master_directory": "research/Verity_AI_Research_Evaluation/",
            "ready_for_phase_10_7": True,
            "data_sources": [
                "research/reports/step_10_6_comparative_metrics.csv",
                "research/reports/step_10_6_per_class_metrics.csv",
                "research/reports/step_10_6_per_scheme_metrics.csv",
                "research/reports/step_10_6_confusion_matrices.json",
                "research/reports/step_10_6_correctness_correlation_matrix.csv",
                "research/reports/step_10_6_model_agreement_matrix.csv",
                "research/reports/step_10_6_dev_test_comparison.csv",
                "research/reports/step_10_6_statistical_comparisons.json",
                "research/reports/step_10_5_5_authoritative_optimization_metrics.json",
            ],
        }, f, indent=2)

    # 8. Integrity manifest
    frozen_checks = {}
    all_ok = True
    for k, (rel_p, exp) in FROZEN_REFERENCES.items():
        act = sha256_file(PROJECT_ROOT / rel_p)
        ok = act == exp
        if not ok:
            all_ok = False
        frozen_checks[k] = {"path": rel_p, "expected_sha256": exp, "actual_sha256": act, "status": "VERIFIED_MATCH" if ok else "MISMATCH"}

    with open(REPORTS_DIR / "step_10_6_integrity_manifest.json", "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": now_iso,
            "phase": "10.6",
            "all_frozen_references_preserved": all_ok,
            "total_test_records": total_records,
            "frozen_reference_artifacts": frozen_checks,
            "test_raw_files": exec_manifest["raw_files"],
        }, f, indent=2)

    print("=== PHASE 10.6 TEST SUMMARY (N=100 per system, 700 total) ===")
    for sid in systems:
        m = test_metrics[sid]
        print(f"{sid}: acc={m['accuracy']*100:5.1f}%, bal={m['balanced_accuracy']*100:5.1f}%, actF1={m['active_macro_f1']:.4f}, wF1={m['weighted_f1']:.4f}, fSUP={m['false_supported_total']} (onCON={m['false_supported_on_contradicted']}), fail={m['execution_failures']}")
    print("P1 (B7 vs B5):", p1)
    print("P2 (B7 vs B6):", p2)
    print("Frozen OK:", all_ok)


if __name__ == "__main__":
    main()
