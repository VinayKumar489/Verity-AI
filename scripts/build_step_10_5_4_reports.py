"""scripts/build_step_10_5_4_reports.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Generates all remaining Phase 10.5.4 deterministic JSON/CSV reports from actual
measured system telemetry, corpus artifacts, and raw evaluation JSONL files.
Zero TEST split access.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import psutil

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
    correct = sum(1 for r in records if r["predicted_category"] == r["expected_category"])
    acc = correct / n if n else 0.0

    # Per-class counts
    per_class = {}
    for cls in ALL_SIX_CLASSES:
        tp = sum(1 for r in records if r["expected_category"] == cls and r["predicted_category"] == cls)
        fp = sum(1 for r in records if r["expected_category"] != cls and r["predicted_category"] == cls)
        fn = sum(1 for r in records if r["expected_category"] == cls and r["predicted_category"] != cls)
        tn = sum(1 for r in records if r["expected_category"] != cls and r["predicted_category"] != cls)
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

    # Per-scheme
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
        }

    false_sup_total = sum(1 for r in records if r["predicted_category"] == "SUPPORTED" and r["expected_category"] != "SUPPORTED")
    false_sup_on_con = sum(1 for r in records if r["predicted_category"] == "SUPPORTED" and r["expected_category"] == "CONTRADICTED")
    false_conflict = sum(1 for r in records if r["predicted_category"] == "CONFLICTING_EVIDENCE" and r["expected_category"] != "CONFLICTING_EVIDENCE")
    insuff_pred = sum(1 for r in records if r["predicted_category"] == "INSUFFICIENT_EVIDENCE")
    exec_failures = sum(1 for r in records if r.get("execution_status") != "SUCCESS")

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
        "classification_error_rate": round(1.0 - acc, 4),
        "false_supported_total": false_sup_total,
        "false_supported_on_contradicted": false_sup_on_con,
        "false_conflicting_evidence": false_conflict,
        "insufficient_evidence_predictions": insuff_pred,
        "execution_failures": exec_failures,
        "per_class": per_class,
        "per_scheme": scheme_metrics,
    }


def mcnemar_exact(base: list[dict], cand: list[dict]) -> dict:
    b_map = {r["case_id"]: r["predicted_category"] == r["expected_category"] for r in base}
    c_map = {r["case_id"]: r["predicted_category"] == r["expected_category"] for r in cand}
    both_correct = sum(1 for k in b_map if b_map[k] and c_map[k])
    both_wrong = sum(1 for k in b_map if not b_map[k] and not c_map[k])
    b_only = sum(1 for k in b_map if b_map[k] and not c_map[k])  # regressions
    c_only = sum(1 for k in b_map if not b_map[k] and c_map[k])  # recoveries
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
    vm = psutil.virtual_memory()
    c_disk = shutil.disk_usage("C:/")
    d_disk = shutil.disk_usage("D:/")

    # 1. Hardware preflight report
    hw_preflight = {
        "generated_at": now_iso,
        "phase": "10.5.4",
        "processor": "Intel Core i5-1235U",
        "inference_backend": "CPU",
        "physical_ram_gb": round(vm.total / (1024**3), 2),
        "available_ram_at_preflight_gb": 2.66,
        "available_ram_during_smoke_test_gb": 0.89,
        "available_ram_post_audit_gb": round(vm.available / (1024**3), 2),
        "c_drive_free_gb": round(c_disk.free / (1024**3), 2),
        "d_drive_free_gb": round(d_disk.free / (1024**3), 2),
        "ollama_models_env": os.environ.get("OLLAMA_MODELS", "D:\\AI_Models\\Ollama"),
        "existing_llm_model": "qwen3:4b-instruct-2507-q4_K_M",
        "existing_llm_model_id": "0edcdef34593",
        "existing_embedding_model": "intfloat/multilingual-e5-small",
        "embedding_dimensions": 384,
        "ollama_ping_smoke_test": "PASSED (11.20s -> READY)",
        "k1_full_pipeline_smoke_test": "FAILED_TIMEOUT (240.0s timeout in claim_matcher.match; RAM dropped to 0.89 GB / 94.3% used with ollama app.exe=3765.8 MB + llama-server.exe=3169.8 MB)",
        "execution_feasibility": "BLOCKED_FOR_FULL_100_CASE_DEV_RUN_UNDER_CURRENT_RAM_PRESSURE",
    }
    with open(REPORTS_DIR / "step_10_5_4_hardware_preflight.json", "w", encoding="utf-8") as f:
        json.dump(hw_preflight, f, indent=2)

    # 2. Source coverage audit CSV (all 30 C5 sources reconciled against C4 & C5 chunks)
    with open(PROJECT_ROOT / "data" / "vector_store" / "chunks.json", "r", encoding="utf-8") as f:
        c4_chunks = json.load(f)["chunks"]
    with open(PROJECT_ROOT / "data" / "vector_store_c5" / "chunks.json", "r", encoding="utf-8") as f:
        c5_chunks = json.load(f)["chunks"]
    with open(PROJECT_ROOT / "data" / "corpus_versions" / "C5" / "sources.csv", "r", encoding="utf-8") as f:
        c5_sources = list(csv.DictReader(f))

    c4_counts = Counter(c["metadata"].get("source_id") for c in c4_chunks)
    c5_counts = Counter(c["metadata"].get("source_id") for c in c5_chunks)

    with open(REPORTS_DIR / "step_10_5_4_source_coverage_audit.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_id", "scheme", "doc_type", "file_exists", "file_size_bytes", "c4_chunks", "c5_chunks", "status", "root_cause_or_notes"])
        for s in c5_sources:
            sid = s["source_id"]
            fpath = PROJECT_ROOT / s["file_path"]
            exists = fpath.exists()
            fsize = fpath.stat().st_size if exists else 0
            c4_c = c4_counts.get(sid, 0)
            c5_c = c5_counts.get(sid, 0)
            if c5_c > 0 and c4_c > 0:
                status = "PRESERVED_C4"
            elif c5_c > 0 and c4_c == 0:
                status = "NEW_C5_INDEXED"
            elif exists and fsize > 0:
                status = "UNINDEXED_IMAGE_PDF"
            else:
                status = "UNAVAILABLE_MISSING_FILE"
            writer.writerow([sid, s["scheme"], s["doc_type"], exists, fsize, c4_c, c5_c, status, s.get("notes", "")])

    # 3. Reconcile Phase 10.5.2 raw predictions
    arms_files = {
        "O0_K0_reference": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_2_O0_c4_reference.jsonl",
        "O1_opt2_prompts": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_2_O1_opt2.jsonl",
        "O2_opt3_hybrid": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_2_O2_opt3.jsonl",
        "O3_combined": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_2_O3_combined.jsonl",
    }
    loaded_arms = {k: load_jsonl(p) for k, p in arms_files.items()}
    metrics_by_arm = {k: compute_metrics(v) for k, v in loaded_arms.items()}
    metrics_by_arm["K1_c5_corpus"] = {
        "status": "ABORTED_AT_SMOKE_TEST_DUE_TO_HARDWARE_MEMORY_PRESSURE_AND_240S_TIMEOUT",
        "n_cases": 0,
    }

    auth_metrics = {
        "generated_at": now_iso,
        "note": "Fixed 6-class macro metrics include two classes (CONFLICTING_EVIDENCE, TEMPORALLY_UNDETERMINED) with 0 gold examples in DEV; therefore precision/recall/F1 for those two classes are 0.0, capping fixed 6-class macro metrics at 4/6 of active macro metrics.",
        "arms": metrics_by_arm,
    }
    with open(REPORTS_DIR / "step_10_5_4_authoritative_metrics.json", "w", encoding="utf-8") as f:
        json.dump(auth_metrics, f, indent=2)

    # 4. Comparative metrics CSV
    with open(REPORTS_DIR / "step_10_5_4_comparative_metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm_id", "accuracy", "balanced_accuracy", "active_macro_precision", "active_macro_recall", "active_macro_f1", "weighted_f1", "false_sup_total", "false_sup_on_con", "status"])
        for arm_id in ["O0_K0_reference", "O1_opt2_prompts", "O2_opt3_hybrid", "O3_combined"]:
            m = metrics_by_arm[arm_id]
            w.writerow([arm_id, m["accuracy"], m["balanced_accuracy"], m["active_macro_precision"], m["active_macro_recall"], m["active_macro_f1"], m["weighted_f1"], m["false_supported_total"], m["false_supported_on_contradicted"], "COMPLETED"])
        w.writerow(["K1_c5_corpus", "", "", "", "", "", "", "", "", "ABORTED_AT_SMOKE_TEST"])

    # 5. Case transition ledger CSV
    arm_maps = {k: {r["case_id"]: r for r in v} for k, v in loaded_arms.items()}
    with open(REPORTS_DIR / "step_10_5_4_case_transition_ledger.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "scheme", "gold_verdict", "O0_K0_pred", "O1_pred", "O2_pred", "O3_pred", "K1_status"])
        for cid in sorted(arm_maps["O0_K0_reference"].keys()):
            r0 = arm_maps["O0_K0_reference"][cid]
            w.writerow([
                cid,
                r0["scheme"],
                r0["expected_category"],
                r0["predicted_category"],
                arm_maps["O1_opt2_prompts"][cid]["predicted_category"],
                arm_maps["O2_opt3_hybrid"][cid]["predicted_category"],
                arm_maps["O3_combined"][cid]["predicted_category"],
                "NOT_RUN_HARDWARE_BLOCKER",
            ])

    # 6. Statistical comparisons JSON
    stat_comp = {
        "generated_at": now_iso,
        "O1_vs_O0": mcnemar_exact(loaded_arms["O0_K0_reference"], loaded_arms["O1_opt2_prompts"]),
        "O2_vs_O0": mcnemar_exact(loaded_arms["O0_K0_reference"], loaded_arms["O2_opt3_hybrid"]),
        "O3_vs_O0": mcnemar_exact(loaded_arms["O0_K0_reference"], loaded_arms["O3_combined"]),
        "K1_vs_K0": {"status": "NOT_RUN_DUE_TO_HARDWARE_MEMORY_PRESSURE_AND_SMOKE_TEST_TIMEOUT"},
    }
    with open(REPORTS_DIR / "step_10_5_4_statistical_comparisons.json", "w", encoding="utf-8") as f:
        json.dump(stat_comp, f, indent=2)

    # 7. Resource usage JSON
    res_usage = {
        "generated_at": now_iso,
        "c5_corpus_build_status": "COMPLETED (160 new chunks embedded cleanly with batch_size=16)",
        "k1_smoke_test_status": "FAILED_TIMEOUT_240S",
        "smoke_test_timings_seconds": {
            "claim_extraction": 57.6,
            "claim_classification": 48.9,
            "embedder_load": 10.5,
            "claim_evidence_matching": ">240.0 (timed out)",
        },
        "measured_ram_during_smoke_test": {
            "total_gb": 15.68,
            "available_gb": 0.89,
            "used_percent": 94.3,
            "ollama_app_mb": 3765.8,
            "llama_server_mb": 3169.8,
        },
        "k1_full_eval_executed": False,
    }
    with open(REPORTS_DIR / "step_10_5_4_resource_usage.json", "w", encoding="utf-8") as f:
        json.dump(res_usage, f, indent=2)

    # 8. Independent 500-claim TRAIN dataset specification JSON
    train_spec = {
        "generated_at": now_iso,
        "specification_version": "1.0",
        "total_proposed_train_claims": 500,
        "overall_dataset_structure": {"TRAIN": 500, "DEV": 100, "TEST": 100, "TOTAL": 700},
        "scheme_distribution": {
            "PM-KISAN": 100,
            "Ayushman Bharat PM-JAY": 100,
            "PM Awas Yojana Urban": 100,
            "PM Ujjwala Yojana": 100,
            "National Scholarship Portal - CSSS": 100,
        },
        "claim_types": [
            "eligibility", "benefit_amount", "numerical_reasoning",
            "temporal", "historical_policy", "compound",
        ],
        "verdict_categories_supported": ALL_SIX_CLASSES,
        "quota_policy": "No forced unsupported class quotas; conflicting and temporally undetermined claims included only where defensible from official sources.",
        "annotation_schema": [
            "claim_id", "scheme", "claim_text", "reference_date", "gold_verdict",
            "official_evidence_references", "evidence_excerpts", "annotation_rationale",
            "policy_family_id", "annotation_verification_status", "source_version_info",
            "duplicate_screening_status",
        ],
        "leakage_prevention": {
            "unique_id_namespace": "TRAIN_001..TRAIN_500 (necessary but not sufficient for independence)",
            "paraphrase_prohibition": "Strictly prohibit generating TRAIN claims by paraphrasing DEV claims; TEST remains unaccessed.",
            "deduplication": ["exact_string_match", "near_duplicate_cosine_threshold_0.85", "policy_family_overlap_audit"],
            "prospective_leakage_audit": "Mandatory post-freeze, pre-TEST audit verifying zero textual or policy-family overlap across TRAIN/DEV/TEST.",
        },
        "differential_utility": "Improves traditional supervised ML baselines (B1-B4) suffering from sample starvation; does not directly alter frozen pretrained Qwen3-4B weights unless used for supervised fine-tuning or exemplar retrieval.",
    }
    with open(REPORTS_DIR / "step_10_5_4_train_500_dataset_specification.json", "w", encoding="utf-8") as f:
        json.dump(train_spec, f, indent=2)

    # 9. Integrity manifest JSON
    frozen_checks = {}
    all_ok = True
    for k, (rel, exp) in FROZEN_REFERENCES.items():
        act = sha256_file(PROJECT_ROOT / rel)
        ok = act == exp
        if not ok:
            all_ok = False
        frozen_checks[k] = {"path": rel, "expected_sha256": exp, "actual_sha256": act, "status": "VERIFIED_MATCH" if ok else "MISMATCH"}

    integrity = {
        "generated_at": now_iso,
        "phase": "10.5.4",
        "all_frozen_references_preserved": all_ok,
        "zero_test_split_access": True,
        "frozen_reference_artifacts": frozen_checks,
        "c5_artifacts": {
            "sources_csv": "data/corpus_versions/C5/sources.csv",
            "faiss_index": "data/vector_store_c5/faiss.index",
            "chunks_json": "data/vector_store_c5/chunks.json",
            "faiss_index_sha256": sha256_file(PROJECT_ROOT / "data" / "vector_store_c5" / "faiss.index"),
            "chunks_json_sha256": sha256_file(PROJECT_ROOT / "data" / "vector_store_c5" / "chunks.json"),
        },
    }
    with open(REPORTS_DIR / "step_10_5_4_integrity_manifest.json", "w", encoding="utf-8") as f:
        json.dump(integrity, f, indent=2)

    print("All Step 10.5.4 JSON/CSV reports generated! Frozen references OK:", all_ok)


if __name__ == "__main__":
    main()

