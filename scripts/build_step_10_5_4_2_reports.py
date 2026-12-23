"""scripts/build_step_10_5_4_2_reports.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Computes full Phase 10.5.4.2 evaluation metrics, K1 vs K0 (and descriptive O1)
comparisons, retrieval manifest, case transition ledger, McNemar statistical tests,
and cryptographic integrity manifest from raw JSONL prediction files.
Zero TEST split access.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, matthews_corrcoef

PROJECT_ROOT = Path("d:/Verity AI")
REPORTS_DIR = PROJECT_ROOT / "research" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

ACTIVE_CLASSES = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
]
ALL_SIX_CLASSES = ACTIVE_CLASSES + [
    "CONFLICTING_EVIDENCE",
    "TEMPORALLY_UNDETERMINED",
]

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


def compute_metrics(records: list[dict]) -> dict:
    n = len(records)
    y_true = [r["expected_category"] for r in records]
    y_pred = [r["predicted_category"] for r in records]
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    acc = correct / n if n else 0.0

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
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "specificity": round(spec, 4) if spec is not None else None,
        }

    active_prec = sum(per_class[c]["precision"] for c in ACTIVE_CLASSES) / len(ACTIVE_CLASSES)
    active_rec = sum(per_class[c]["recall"] for c in ACTIVE_CLASSES) / len(ACTIVE_CLASSES)
    active_f1 = sum(per_class[c]["f1"] for c in ACTIVE_CLASSES) / len(ACTIVE_CLASSES)
    bal_acc = active_rec

    fixed6_prec = sum(per_class[c]["precision"] for c in ALL_SIX_CLASSES) / len(ALL_SIX_CLASSES)
    fixed6_rec = sum(per_class[c]["recall"] for c in ALL_SIX_CLASSES) / len(ALL_SIX_CLASSES)
    fixed6_f1 = sum(per_class[c]["f1"] for c in ALL_SIX_CLASSES) / len(ALL_SIX_CLASSES)

    w_prec = sum(per_class[c]["precision"] * per_class[c]["gold_support"] for c in ACTIVE_CLASSES) / n
    w_rec = sum(per_class[c]["recall"] * per_class[c]["gold_support"] for c in ACTIVE_CLASSES) / n
    w_f1 = sum(per_class[c]["f1"] * per_class[c]["gold_support"] for c in ACTIVE_CLASSES) / n

    mcc = float(matthews_corrcoef(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))

    cm = {g: {p: 0 for p in ALL_SIX_CLASSES} for g in ACTIVE_CLASSES}
    for yt, yp in zip(y_true, y_pred):
        if yt in cm and yp in cm[yt]:
            cm[yt][yp] += 1

    by_scheme = defaultdict(list)
    for r in records:
        by_scheme[r["scheme"]].append(r)
    scheme_metrics = {}
    for sch, rows in sorted(by_scheme.items()):
        sc = sum(1 for r in rows if r["predicted_category"] == r["expected_category"])
        scheme_metrics[sch] = {
            "total": len(rows),
            "correct": sc,
            "accuracy": round(sc / len(rows), 4),
            "false_supported": sum(1 for r in rows if r["predicted_category"] == "SUPPORTED" and r["expected_category"] != "SUPPORTED"),
        }

    false_sup_total = sum(1 for r in records if r["predicted_category"] == "SUPPORTED" and r["expected_category"] != "SUPPORTED")
    false_sup_on_con = sum(1 for r in records if r["predicted_category"] == "SUPPORTED" and r["expected_category"] == "CONTRADICTED")
    exec_failures = sum(1 for r in records if r.get("execution_status") != "SUCCESS")

    latencies_ms = [r.get("processing_time_ms", 0.0) for r in records if r.get("processing_time_ms") is not None]
    latencies_ms_sorted = sorted(latencies_ms)
    mean_lat_s = (sum(latencies_ms) / len(latencies_ms) / 1000.0) if latencies_ms else 0.0
    med_lat_s = (latencies_ms_sorted[len(latencies_ms_sorted) // 2] / 1000.0) if latencies_ms else 0.0
    p95_lat_s = (latencies_ms_sorted[int(0.95 * (len(latencies_ms_sorted) - 1))] / 1000.0) if latencies_ms else 0.0

    return {
        "n_cases": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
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
        "matthews_corrcoef": round(mcc, 4),
        "cohens_kappa": round(kappa, 4),
        "false_supported_total": false_sup_total,
        "false_supported_on_contradicted": false_sup_on_con,
        "execution_failures": exec_failures,
        "mean_latency_s": round(mean_lat_s, 2),
        "median_latency_s": round(med_lat_s, 2),
        "p95_latency_s": round(p95_lat_s, 2),
        "confusion_matrix": cm,
        "per_class": per_class,
        "per_scheme": scheme_metrics,
    }


def mcnemar_exact(base: list[dict], cand: list[dict]) -> dict:
    b_map = {r["case_id"]: r["predicted_category"] == r["expected_category"] for r in base}
    c_map = {r["case_id"]: r["predicted_category"] == r["expected_category"] for r in cand}
    both_correct = sum(1 for k in b_map if b_map[k] and c_map[k])
    both_wrong = sum(1 for k in b_map if not b_map[k] and not c_map[k])
    b_only = sum(1 for k in b_map if b_map[k] and not c_map[k])
    c_only = sum(1 for k in b_map if not b_map[k] and c_map[k])
    n_disc = b_only + c_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b_only, c_only)
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1)))
    diff = (c_only - b_only) / len(b_map)
    se = math.sqrt((b_only + c_only - (c_only - b_only) ** 2 / len(b_map))) / len(b_map)
    return {
        "both_correct": both_correct,
        "both_incorrect": both_wrong,
        "correct_to_incorrect_regressions": b_only,
        "incorrect_to_correct_recoveries": c_only,
        "paired_accuracy_difference": round(diff, 4),
        "paired_95_ci": [round(diff - 1.96 * se, 4), round(diff + 1.96 * se, 4)],
        "mcnemar_exact_two_sided_p": round(p_val, 4),
    }


def main() -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    k0_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_2_O0_c4_reference.jsonl"
    o1_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_2_O1_opt2.jsonl"
    k1_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_4_2_K1_c5_decoupled.jsonl"

    k0_rows = load_jsonl(k0_path)
    o1_rows = load_jsonl(o1_path)
    k1_rows = load_jsonl(k1_path)
    assert len(k1_rows) == 100, f"Expected 100 K1 records, got {len(k1_rows)}"

    m_k0 = compute_metrics(k0_rows)
    m_o1 = compute_metrics(o1_rows)
    m_k1 = compute_metrics(k1_rows)

    # Retrieval manifest (comparing K0 vs K1 retrieved sources & evidence IDs)
    k0_map = {r["case_id"]: r for r in k0_rows}
    k1_map = {r["case_id"]: r for r in k1_rows}
    o1_map = {r["case_id"]: r for r in o1_rows}

    c5_new_sources = {
        "PMJAY_BE_IDENTIFICATION_2022", "PMJAY_PORTABILITY_2022", "PMJAY_CLAIM_SETTLEMENT_2022",
        "PMJAY_HOSPITAL_TXN_2022", "PMJAY_GRIEVANCE_2022", "PMJAY_PIB_UHC_NOTE",
        "PMJAY_PIB_EXPANSION", "PMJAY_PIB_OVERVIEW", "PMUY_ABOUT_PORTAL",
        "PMUY_PIB_SUBSIDY_2025", "PMUY_PIB_UJJWALA2_2021",
    }
    cases_with_new_c5_sources = []
    cases_with_ev_change = 0
    new_src_counts = Counter()
    for cid, r1 in k1_map.items():
        r0 = k0_map[cid]
        s0 = set(r0.get("retrieved_source_ids", []))
        s1 = set(r1.get("retrieved_source_ids", []))
        if set(r0.get("retrieved_evidence_ids", [])) != set(r1.get("retrieved_evidence_ids", [])) or s0 != s1:
            cases_with_ev_change += 1
        newly = s1 & c5_new_sources
        if newly:
            cases_with_new_c5_sources.append({"case_id": cid, "scheme": r1["scheme"], "new_c5_sources": sorted(newly)})
            for ns in newly:
                new_src_counts[ns] += 1

    retrieval_manifest = {
        "generated_at": now_iso,
        "phase": "10.5.4.2",
        "total_dev_cases": len(k1_rows),
        "cases_with_evidence_or_source_changes_vs_k0": cases_with_ev_change,
        "cases_retrieving_new_c5_sources": len(cases_with_new_c5_sources),
        "new_c5_source_retrieval_counts": dict(new_src_counts),
        "cases_detail": cases_with_new_c5_sources,
    }
    with open(REPORTS_DIR / "step_10_5_4_2_retrieval_manifest.json", "w", encoding="utf-8") as f:
        json.dump(retrieval_manifest, f, indent=2)

    # Prospective screening criteria evaluation
    screening = {
        "accuracy_gt_k0": m_k1["accuracy"] > m_k0["accuracy"],
        "balanced_accuracy_gt_k0": m_k1["balanced_accuracy"] > m_k0["balanced_accuracy"],
        "active_macro_f1_gt_k0": m_k1["active_macro_f1"] > m_k0["active_macro_f1"],
        "active_macro_precision_no_decline": m_k1["active_macro_precision"] >= m_k0["active_macro_precision"],
        "active_macro_recall_no_decline": m_k1["active_macro_recall"] >= m_k0["active_macro_recall"],
        "false_supported_le_2": m_k1["false_supported_total"] <= 2,
        "false_supported_on_contradicted_le_1": m_k1["false_supported_on_contradicted"] <= 1,
        "zero_execution_failures": m_k1["execution_failures"] == 0,
    }

    auth_metrics = {
        "generated_at": now_iso,
        "phase": "10.5.4.2",
        "protocol_disclosure": "K1 executed via 3-phase semantically equivalent decoupled execution with authorized 480.0s timeout (vs 240.0s in K0/O1). Strict execution parity is not claimed due to timeout policy difference.",
        "prospective_screening_gates": screening,
        "arms": {
            "K0_c4_reference": m_k0,
            "O1_opt2_reference": m_o1,
            "K1_c5_decoupled": m_k1,
        },
    }
    with open(REPORTS_DIR / "step_10_5_4_2_authoritative_metrics.json", "w", encoding="utf-8") as f:
        json.dump(auth_metrics, f, indent=2)

    with open(REPORTS_DIR / "step_10_5_4_2_comparative_metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm_id", "accuracy", "balanced_accuracy", "active_macro_precision", "active_macro_recall", "active_macro_f1", "weighted_f1", "mcc", "cohens_kappa", "false_sup_total", "false_sup_on_con", "exec_failures"])
        for aid, m in [("K0_c4_reference", m_k0), ("O1_opt2_reference", m_o1), ("K1_c5_decoupled", m_k1)]:
            w.writerow([aid, m["accuracy"], m["balanced_accuracy"], m["active_macro_precision"], m["active_macro_recall"], m["active_macro_f1"], m["weighted_f1"], m["matthews_corrcoef"], m["cohens_kappa"], m["false_supported_total"], m["false_supported_on_contradicted"], m["execution_failures"]])

    with open(REPORTS_DIR / "step_10_5_4_2_case_transition_ledger.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "scheme", "gold_verdict", "K0_pred", "K1_pred", "O1_pred", "K0_correct", "K1_correct", "transition_K0_to_K1", "K1_retrieved_sources"])
        for cid in sorted(k0_map.keys()):
            r0 = k0_map[cid]
            r1 = k1_map[cid]
            ro = o1_map[cid]
            c0 = r0["predicted_category"] == r0["expected_category"]
            c1 = r1["predicted_category"] == r1["expected_category"]
            trans = "BOTH_CORRECT" if (c0 and c1) else ("BOTH_WRONG" if (not c0 and not c1) else ("RECOVERY" if c1 else "REGRESSION"))
            w.writerow([cid, r0["scheme"], r0["expected_category"], r0["predicted_category"], r1["predicted_category"], ro["predicted_category"], c0, c1, trans, ";".join(r1.get("retrieved_source_ids", []))])

    stat_comp = {
        "generated_at": now_iso,
        "K1_vs_K0": mcnemar_exact(k0_rows, k1_rows),
        "K1_vs_O1_descriptive": mcnemar_exact(o1_rows, k1_rows),
    }
    with open(REPORTS_DIR / "step_10_5_4_2_statistical_comparisons.json", "w", encoding="utf-8") as f:
        json.dump(stat_comp, f, indent=2)

    frozen_checks = {}
    all_ok = True
    for k, (rel, exp) in FROZEN_REFERENCES.items():
        act = sha256_file(PROJECT_ROOT / rel)
        ok = act == exp
        if not ok:
            all_ok = False
        frozen_checks[k] = {"path": rel, "expected_sha256": exp, "actual_sha256": act, "status": "VERIFIED_MATCH" if ok else "MISMATCH"}

    with open(PROJECT_ROOT / "data" / "vector_store_c5" / "index_manifest.json", "r", encoding="utf-8") as f:
        c5m = json.load(f)
    c5_faiss_act = sha256_file(PROJECT_ROOT / "data" / "vector_store_c5" / "faiss.index")
    c5_chunks_act = sha256_file(PROJECT_ROOT / "data" / "vector_store_c5" / "chunks.json")
    c5_ok = (c5_faiss_act == c5m["faiss_index_sha256"]) and (c5_chunks_act == c5m["chunks_json_sha256"])

    integrity = {
        "generated_at": now_iso,
        "phase": "10.5.4.2",
        "all_frozen_references_preserved": all_ok,
        "c5_corpus_preserved": c5_ok,
        "zero_test_split_access": True,
        "k1_raw_predictions_path": str(k1_path.relative_to(PROJECT_ROOT)),
        "k1_raw_predictions_sha256": sha256_file(k1_path),
        "k1_records_count": len(k1_rows),
        "frozen_reference_artifacts": frozen_checks,
    }
    with open(REPORTS_DIR / "step_10_5_4_2_integrity_manifest.json", "w", encoding="utf-8") as f:
        json.dump(integrity, f, indent=2)

    print("=== K0 vs K1 SUMMARY ===")
    print(f"K0: acc={m_k0['accuracy']:.4f}, bal={m_k0['balanced_accuracy']:.4f}, F1={m_k0['active_macro_f1']:.4f}, false_sup={m_k0['false_supported_total']} (on CON={m_k0['false_supported_on_contradicted']})")
    print(f"K1: acc={m_k1['accuracy']:.4f}, bal={m_k1['balanced_accuracy']:.4f}, F1={m_k1['active_macro_f1']:.4f}, false_sup={m_k1['false_supported_total']} (on CON={m_k1['false_supported_on_contradicted']})")
    print("K1 per-scheme:", json.dumps(m_k1["per_scheme"], indent=2))
    print("K0 per-scheme:", json.dumps(m_k0["per_scheme"], indent=2))
    print("McNemar K1 vs K0:", stat_comp["K1_vs_K0"])
    print("Screening gates:", screening)
    print("Frozen OK:", all_ok, "| C5 OK:", c5_ok)


if __name__ == "__main__":
    main()
