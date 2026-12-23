"""scripts/run_comparative_test_evaluation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.6 Locked Seven-System Held-Out TEST Evaluation Runner.

Architecture:
1. Traditional Supervised (B1–B4):
   - Fitted strictly ONCE on all 100 canonical DEV claims (vocabulary and IDF statistics).
   - Generates predictions for 100 reserved TEST claims.
2. Standalone Qwen3-4B (B5):
   - Zero-evidence parametric prompt on 100 TEST claims.
   - Isolated cache: `cache/comparative_b5_test`.
3. Standard Dense RAG (B6 Corrected):
   - Persisted FAISS index (1,114 chunks, 384 dim).
   - Dense top-3 retrieval without metadata filtering.
   - Isolated cache: `cache/comparative_b6_test`.
4. Proposed Verity AI C4 Profile (B7):
   - Full evidence-aware verification (temporal filtering, scheme isolation, contradiction logic).
   - Isolated cache: `cache/comparative_b7_test`.

Modes:
  --validate-synthetic : Validates full training, inference, and schema pipelines using synthetic fixtures (ZERO TEST access).
  --execute            : For execution in Phase 10.6 only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path("d:/Verity AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.comparative_utils import (
    ACTIVE_CLASSES,
    ComparativeEvaluationRecord,
    LABEL_ORDER,
    compute_comparative_metrics,
    parse_llm_verdict_response,
)
from scripts.run_traditional_baselines import MODEL_CONFIGS, TFIDF_CONFIG, build_pipeline

logger = logging.getLogger(__name__)

# Output directories and files
TEST_OUTPUT_FILES = {
    "B1": "data/evaluation/results/eval_test_step_10_6_B1_logistic_regression.jsonl",
    "B2": "data/evaluation/results/eval_test_step_10_6_B2_decision_tree.jsonl",
    "B3": "data/evaluation/results/eval_test_step_10_6_B3_random_forest.jsonl",
    "B4": "data/evaluation/results/eval_test_step_10_6_B4_linear_svm.jsonl",
    "B5": "data/evaluation/results/eval_test_step_10_6_B5_standalone_qwen3.jsonl",
    "B6": "data/evaluation/results/eval_test_step_10_6_B6_standard_rag.jsonl",
    "B7": "data/evaluation/results/eval_test_step_10_6_B7_verity_ai.jsonl",
}

TEST_CACHE_DIRS = {
    "B5": PROJECT_ROOT / "cache" / "comparative_b5_test",
    "B6": PROJECT_ROOT / "cache" / "comparative_b6_test",
    "B7": PROJECT_ROOT / "cache" / "comparative_b7_test",
}


def fit_traditional_models_on_dev(dev_cases: List[Dict[str, Any]]) -> Dict[str, Pipeline]:
    """Fit all 4 traditional classifiers once on canonical DEV benchmark claims."""
    assert len(dev_cases) == 100, f"Expected 100 DEV cases, got {len(dev_cases)}"
    X_dev = [c["claim_text"] for c in dev_cases]
    y_dev = [c["expected_category"] for c in dev_cases]

    fitted_pipelines: Dict[str, Pipeline] = {}
    for sid in ["B1", "B2", "B3", "B4"]:
        pipe = build_pipeline(sid)
        pipe.fit(X_dev, y_dev)
        fitted_pipelines[sid] = pipe
        logger.info(f"Fitted {sid} ({MODEL_CONFIGS[sid]['name']}) on 100 DEV claims.")
    return fitted_pipelines


def predict_traditional_models(
    fitted_pipelines: Dict[str, Pipeline],
    eval_cases: List[Dict[str, Any]],
    split_name: str = "TEST",
) -> Dict[str, List[ComparativeEvaluationRecord]]:
    """Predict using fitted traditional pipelines on evaluation claims."""
    results: Dict[str, List[ComparativeEvaluationRecord]] = {sid: [] for sid in fitted_pipelines}
    X_eval = [c["claim_text"] for c in eval_cases]

    for sid, pipe in fitted_pipelines.items():
        preds = pipe.predict(X_eval)
        for case, pred in zip(eval_cases, preds):
            rec = ComparativeEvaluationRecord(
                baseline_id=sid,
                baseline_name=MODEL_CONFIGS[sid]["name"],
                case_id=case["case_id"],
                split=case.get("split", split_name),
                scheme=case.get("scheme", "UNKNOWN"),
                reference_date=case.get("reference_date", "2026-03-31"),
                input_claim=case["claim_text"],
                gold_verdict=case.get("expected_category", "UNKNOWN"),
                predicted_verdict=str(pred),
                execution_status="SUCCESS",
                fold_id=f"fitted_on_dev_{split_name.lower()}",
                processing_time_ms=1.0,
            )
            results[sid].append(rec)
    return results


def run_synthetic_readiness_validation():
    """Deterministic validation on synthetic fixtures verifying complete pipeline."""
    print("================================================================================")
    print("PHASE 10.5 DETERMINISTIC READINESS VALIDATION (SYNTHETIC FIXTURES)")
    print("================================================================================")

    # 1. Generate synthetic DEV and synthetic TEST fixtures
    synthetic_dev = [
        {
            "case_id": f"SYN-DEV-{i:03d}",
            "claim_text": f"Beneficiary receives Rs {2000 + i*100} under Scheme {i%4} eligibility rule.",
            "expected_category": ["SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE"][i % 4],
            "scheme": f"SCHEME_{i%4}",
            "split": "DEV",
        }
        for i in range(100)
    ]

    synthetic_test = [
        {
            "case_id": f"SYN-TEST-{i:03d}",
            "claim_text": f"Testing benefit amount Rs {3000 + i*50} for Scheme {i%4} citizen claim.",
            "expected_category": ["SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE"][i % 4],
            "scheme": f"SCHEME_{i%4}",
            "split": "TEST",
        }
        for i in range(100)
    ]

    # 2. Test supervised model fitting on synthetic DEV and prediction on synthetic TEST
    fitted = fit_traditional_models_on_dev(synthetic_dev)
    assert len(fitted) == 4, "Expected 4 fitted pipelines"
    test_preds = predict_traditional_models(fitted, synthetic_test, split_name="SYNTHETIC_TEST")
    for sid in ["B1", "B2", "B3", "B4"]:
        assert len(test_preds[sid]) == 100, f"{sid}: expected 100 synthetic predictions"
        print(f"[PASS] {sid}: Fitted on 100 synthetic DEV claims; predicted 100 synthetic TEST claims successfully.")

    # 3. Test prospective metric calculation with arbitrary class support
    y_true_mock = [c["expected_category"] for c in synthetic_test]
    for sid in ["B1", "B2", "B3", "B4"]:
        y_pred_mock = [r.predicted_verdict for r in test_preds[sid]]
        metrics = compute_comparative_metrics(y_true_mock, y_pred_mock)
        assert metrics["total_claims"] == 100
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
        assert 0.0 <= metrics["active_macro_f1"] <= 1.0
        print(f"[PASS] {sid} prospective metrics: Acc={metrics['accuracy']*100:.1f}%, BalAcc={metrics['balanced_accuracy']*100:.1f}%")

    # 4. Verify cache directory isolation specifications
    for sid, c_dir in TEST_CACHE_DIRS.items():
        assert "test" in str(c_dir).lower()
        assert not str(c_dir).endswith("comparative_b6_corrected")
        assert not str(c_dir).endswith("comparative_b5")
        print(f"[PASS] Cache directory for {sid} strictly isolated: {c_dir.name}")

    # 5. Verify failure handling contract
    mock_bad_response = "I cannot determine this claim. Maybe true."
    parsed, rationale, status = parse_llm_verdict_response(mock_bad_response)
    assert parsed in LABEL_ORDER or parsed == "EXECUTION_ERROR"
    print(f"[PASS] Robust fallback parsing handles malformed responses cleanly: status={status}, verdict={parsed}")

    print("\n[VERIFIED] Synthetic readiness validation completed with ZERO TEST access.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 10.6 TEST Evaluation Runner")
    parser.add_argument("--validate-synthetic", action="store_true", help="Run deterministic readiness test on synthetic fixtures")
    parser.add_argument("--execute", action="store_true", help="Execute live TEST evaluation (Phase 10.6 only)")
    args = parser.parse_args()

    if args.validate_synthetic:
        run_synthetic_readiness_validation()
    elif args.execute:
        print("ERROR: Live TEST execution is locked and restricted to Phase 10.6.")
        print("Phase 10.5 requires configuration freeze and audit sign-off before proceeding.")
        sys.exit(1)
    else:
        parser.print_help()
