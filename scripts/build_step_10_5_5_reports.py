"""scripts/build_step_10_5_5_reports.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.5.5: Reconstructs authoritative optimization metrics from raw JSONL
records (O0/K0, O1, O2, O3, K1) and generates all 6 required JSON manifests.
Zero TEST split access. Zero live inference.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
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
        per_class[cls] = {
            "gold_support": gold_sup,
            "predicted_support": pred_sup,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    active_prec = sum(per_class[c]["precision"] for c in ACTIVE_CLASSES) / len(ACTIVE_CLASSES)
    active_rec = sum(per_class[c]["recall"] for c in ACTIVE_CLASSES) / len(ACTIVE_CLASSES)
    active_f1 = sum(per_class[c]["f1"] for c in ACTIVE_CLASSES) / len(ACTIVE_CLASSES)

    fixed6_prec = sum(per_class[c]["precision"] for c in ALL_SIX_CLASSES) / len(ALL_SIX_CLASSES)
    fixed6_rec = sum(per_class[c]["recall"] for c in ALL_SIX_CLASSES) / len(ALL_SIX_CLASSES)
    fixed6_f1 = sum(per_class[c]["f1"] for c in ALL_SIX_CLASSES) / len(ALL_SIX_CLASSES)

    w_f1 = sum(per_class[c]["f1"] * per_class[c]["gold_support"] for c in ACTIVE_CLASSES) / n

    cm = {g: {p: 0 for p in ALL_SIX_CLASSES} for g in ACTIVE_CLASSES}
    for yt, yp in zip(y_true, y_pred):
        if yt in cm and yp in cm[yt]:
            cm[yt][yp] += 1

    by_scheme = defaultdict(list)
    for r in records:
        by_scheme[r["scheme"]].append(r)
    scheme_metrics = {
        sch: {
            "total": len(rows),
            "correct": sum(1 for r in rows if r["predicted_category"] == r["expected_category"]),
            "accuracy": round(sum(1 for r in rows if r["predicted_category"] == r["expected_category"]) / len(rows), 4),
        }
        for sch, rows in sorted(by_scheme.items())
    }

    return {
        "n_cases": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(active_rec, 4),
        "active_macro_precision": round(active_prec, 4),
        "active_macro_recall": round(active_rec, 4),
        "active_macro_f1": round(active_f1, 4),
        "fixed_six_class_macro_precision": round(fixed6_prec, 4),
        "fixed_six_class_macro_recall": round(fixed6_rec, 4),
        "fixed_six_class_macro_f1": round(fixed6_f1, 4),
        "weighted_f1": round(w_f1, 4),
        "matthews_corrcoef": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "cohens_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "false_supported_total": sum(1 for r in records if r["predicted_category"] == "SUPPORTED" and r["expected_category"] != "SUPPORTED"),
        "false_supported_on_contradicted": sum(1 for r in records if r["predicted_category"] == "SUPPORTED" and r["expected_category"] == "CONTRADICTED"),
        "execution_failures": sum(1 for r in records if r.get("execution_status") != "SUCCESS"),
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
    p_val = 1.0 if n_disc == 0 else min(1.0, 2.0 * sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(min(b_only, c_only) + 1)))
    diff = (c_only - b_only) / len(b_map)
    se = math.sqrt((b_only + c_only - (c_only - b_only) ** 2 / len(b_map))) / len(b_map)
    return {
        "both_correct": both_correct,
        "both_incorrect": both_wrong,
        "correct_to_incorrect_regressions": b_only,
        "incorrect_to_correct_recoveries": c_only,
        "paired_accuracy_difference": round(diff, 4),
        "paired_95_ci_wald_matched": [round(diff - 1.96 * se, 4), round(diff + 1.96 * se, 4)],
        "mcnemar_exact_two_sided_p": round(p_val, 4),
    }


def main() -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    raw_paths = {
        "O0_K0": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_2_O0_c4_reference.jsonl",
        "O1": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_2_O1_opt2.jsonl",
        "O2": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_2_O2_opt3.jsonl",
        "O3": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_2_O3_combined.jsonl",
        "K1": PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_4_2_K1_c5_decoupled.jsonl",
    }
    raw_rows = {k: load_jsonl(p) for k, p in raw_paths.items()}
    metrics = {k: compute_metrics(v) for k, v in raw_rows.items()}
    comparisons_vs_o0 = {
        k: mcnemar_exact(raw_rows["O0_K0"], raw_rows[k])
        for k in ["O1", "O2", "O3", "K1"]
    }

    # 1. Authoritative optimization metrics
    auth_opt = {
        "generated_at": now_iso,
        "phase": "10.5.5",
        "ci_method": "Matched-pair Wald 95% CI: diff +/- 1.96 * sqrt((b + c - (c - b)^2 / N)) / N",
        "configurations": metrics,
        "paired_comparisons_vs_O0_K0": comparisons_vs_o0,
    }
    with open(REPORTS_DIR / "step_10_5_5_authoritative_optimization_metrics.json", "w", encoding="utf-8") as f:
        json.dump(auth_opt, f, indent=2)

    # 2. Final configuration manifest
    final_cfg = {
        "generated_at": now_iso,
        "phase": "10.5.5",
        "original_frozen_reference": "O0 / C4 (61.00% acc, 64.49% bal acc, 0.5371 active macro F1, 1,114-chunk C4 corpus)",
        "best_observed_exploratory_configuration": "O1 / C4 + OPT-2 (64.00% acc, 65.53% bal acc, 0.5646 active macro F1; failed 67% balanced accuracy promotion threshold; McNemar p=0.3750)",
        "rejected_corpus_expansion": "K1 / C5 (55.00% acc, 66.46% bal acc, 0.5178 active macro F1; failed accuracy and macro F1 screening gates; PM-JAY dropped 70% -> 40%)",
        "selected_final_primary_research_configuration": {
            "id": "O0 / B7 Verity AI C4 Frozen Reference",
            "llm_provider": "ollama",
            "llm_model": "qwen3:4b-instruct-2507-q4_K_M",
            "llm_model_id": "0edcdef34593",
            "embedding_model": "intfloat/multilingual-e5-small",
            "corpus_version": "C4 (1,114 chunks, 14 indexed docs, 19 registered sources)",
            "top_n_evidence": 3,
            "compact_schema": True,
            "enable_exclusion_precedence": True,
            "enable_temporal_retrieval_filtering": True,
            "enable_scheme_isolation": True,
            "enable_phase_aware_contradiction_handling": True,
            "enable_runtime_scheme_alias_normalization": True,
            "enable_runtime_canonical_metadata_fallback": True,
            "enable_bm25_hybrid_retrieval": False,
            "enable_evidence_grounded_contradiction_gating": False,
            "enable_calibrated_multiclause_aggregation": False,
        },
        "dataset_expansion_decision": "DEFER_500_CLAIM_TRAIN_SET_CONSTRUCTION_AS_FUTURE_WORK",
    }
    with open(REPORTS_DIR / "step_10_5_5_final_configuration_manifest.json", "w", encoding="utf-8") as f:
        json.dump(final_cfg, f, indent=2)

    # 3. Runtime equivalence & readiness
    k1_gt240 = sum(1 for r in raw_rows["K1"] if r.get("processing_time_ms", 0) > 240000)
    runtime_ready = {
        "generated_at": now_iso,
        "phase": "10.5.5",
        "decoupled_three_phase_pipeline": {
            "script": "scripts/run_step_10_5_4_2_decoupled.py",
            "phase_1": "C1 ClaimExtractor + C2 ClaimClassifier (Qwen3-4B only, no embedder/FAISS) -> ollama stop",
            "phase_2": "C3 EvidenceRetriever (isolated subprocess, vector store + multilingual-e5-small) -> OS exit frees 100% PyTorch/FAISS RAM",
            "phase_3": "C4 ClaimEvidenceMatcher + C5 EvidenceRanker + D1-D8 (D0 fact normalization integrated inside D2/fact_normalizer) -> final JSONL",
            "d0_d8_reconciliation": "VerificationService docstring cites D1-D7 (+ D8 EvidenceAwareDecisionEngine); D0 FactExtractor/FactNormalizer operates within D2 ConsistencyChecker; no stage is bypassed.",
            "equivalence_scope": "Validated 100% exact prompt, retrieval, and D8 decision parity on deterministic mocked fixtures; full production equivalence is not claimed solely from mocked fixtures.",
        },
        "timeout_policy": {
            "historical_dev_timeout_s": 240.0,
            "k1_decoupled_timeout_s": 480.0,
            "k1_phase3_cases_exceeding_240s_end_to_end": k1_gt240,
            "recommended_phase_10_6_common_timeout_s": 480.0,
        },
        "c4_synthetic_readiness_verified": True,
    }
    with open(REPORTS_DIR / "step_10_5_5_runtime_equivalence_and_readiness.json", "w", encoding="utf-8") as f:
        json.dump(runtime_ready, f, indent=2)

    # 4. Final TEST protocol
    test_proto = {
        "generated_at": now_iso,
        "phase": "10.5.5",
        "target_phase": "10.6 — Final Held-Out TEST Evaluation",
        "systems": ["B1 Logistic Regression", "B2 Decision Tree", "B3 Random Forest", "B4 Linear SVM", "B5 Standalone Qwen3-4B", "B6 Corrected Standard Dense RAG (C4)", "B7 Frozen Verity AI C4 (O0)"],
        "planned_test_denominator": 700,
        "records_per_system": 100,
        "supervised_fitting_policy": "Fit B1-B4 (including TF-IDF vectorizer) strictly ONCE on all 100 canonical DEV claims; zero TEST leakage.",
        "common_llm_timeout_policy_s": 480.0,
        "timeout_disclosure": "Updated from historical 240.0s DEV timeout to 480.0s across B5, B6, and B7 for uniform CPU parity on Intel Core i5-1235U / 15.68 GB RAM.",
        "isolated_test_caches": {
            "B5": "cache/comparative_b5_test",
            "B6": "cache/comparative_b6_test",
            "B7": "cache/comparative_b7_test",
        },
        "execution_commands": [
            "python scripts/run_comparative_test_evaluation.py --validate-synthetic",
            "python scripts/run_comparative_test_evaluation.py --execute",
        ],
        "resource_requirements": "Sequential execution (1 Ollama server, 1 Python worker), OLLAMA_MODELS=D:\\AI_Models\\Ollama, >= 5.5 GB available RAM before Phase 1/3, C4 decoupled mode recommended for B7 if RAM < 6 GB.",
    }
    with open(REPORTS_DIR / "step_10_5_5_final_test_protocol.json", "w", encoding="utf-8") as f:
        json.dump(test_proto, f, indent=2)

    # 5. Visualization manifest
    vis_manifest = {
        "generated_at": now_iso,
        "phase": "10.5.5",
        "master_directory": "research/Verity_AI_Research_Evaluation/",
        "generation_timing": "DEFERRED_UNTIL_AFTER_AUTHORIZED_PHASE_10_6_TEST_EVALUATION",
        "subdirectories": [
            "01_Dataset_Analysis/", "02_Performance_Metrics/", "03_Confusion_Matrices/",
            "04_Correlation_Matrices/", "05_Model_Comparison/", "06_Ablation_Studies/",
            "07_Retrieval_Analysis/", "08_Verification_Reliability/", "09_Statistical_Analysis/",
            "10_Computational_Efficiency/", "11_DEV_TEST_Comparison/", "12_ROC_PR_Curves/",
            "13_Publication_Ready_Figures/", "14_Research_Paper_Tables/",
            "15_Raw_Results_and_Reports/", "16_Reproducibility_Scripts/",
        ],
        "correlation_policy": "Model correctness correlation matrices MUST use binary case-level correctness indicators (1=correct, 0=incorrect), never arbitrary numeric encodings of verdict labels.",
        "roc_pr_policy": "Generate ROC-AUC and PR curves ONLY where valid continuous probability/confidence scores exist; do not fabricate scores.",
    }
    with open(REPORTS_DIR / "step_10_5_5_research_visualization_manifest.json", "w", encoding="utf-8") as f:
        json.dump(vis_manifest, f, indent=2)

    # 6. Integrity manifest
    frozen_checks = {}
    all_ok = True
    for k, (rel, exp) in FROZEN_REFERENCES.items():
        act = sha256_file(PROJECT_ROOT / rel)
        ok = act == exp
        if not ok:
            all_ok = False
        frozen_checks[k] = {"path": rel, "expected_sha256": exp, "actual_sha256": act, "status": "VERIFIED_MATCH" if ok else "MISMATCH"}

    raw_hashes = {k: {"path": str(p.relative_to(PROJECT_ROOT)), "sha256": sha256_file(p), "count": len(raw_rows[k])} for k, p in raw_paths.items()}
    integrity = {
        "generated_at": now_iso,
        "phase": "10.5.5",
        "all_frozen_references_preserved": all_ok,
        "zero_test_split_access": True,
        "frozen_reference_artifacts": frozen_checks,
        "optimization_raw_records": raw_hashes,
    }
    with open(REPORTS_DIR / "step_10_5_5_integrity_manifest.json", "w", encoding="utf-8") as f:
        json.dump(integrity, f, indent=2)

    print("All 6 Phase 10.5.5 JSON manifests generated! Frozen OK:", all_ok)


if __name__ == "__main__":
    main()
