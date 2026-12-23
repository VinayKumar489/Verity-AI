"""scripts/run_traditional_baselines.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10 Comparative Baselines: Group A Traditional Supervised Classifiers (B1–B4).

Implements 5-fold stratified cross-validation on the canonical DEV benchmark using:
- B1: TF-IDF + Logistic Regression
- B2: TF-IDF + Decision Tree
- B3: TF-IDF + Random Forest
- B4: TF-IDF + Linear Support Vector Machine

Features:
- Fit vectorizer strictly on training folds (80 cases); transform validation folds (20 cases).
- Feature isolation: Model receives strictly `claim_text` (no gold labels, no case IDs, no external metadata).
- Deterministic seed: random_state=42 across all estimators and fold splits.
- Output: Standard ComparativeEvaluationRecord JSONL files (pooled out-of-fold predictions).

Usage:
  python scripts/run_traditional_baselines.py --validate-only  # Deterministic test on synthetic data (Phase 10.2 default)
  python scripts/run_traditional_baselines.py --execute        # Full DEV execution (Phase 10.3)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path("d:/Verity AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.comparative_utils import ComparativeEvaluationRecord, compute_comparative_metrics

logger = logging.getLogger(__name__)

# Approved Phase 10.1 Feature Configuration
TFIDF_CONFIG: Dict[str, Any] = {
    "lowercase": True,
    "strip_accents": "unicode",
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 500,
    "sublinear_tf": True,
    "norm": "l2",
}

# Approved Estimator Configurations
MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "B1": {
        "name": "TF-IDF + Logistic Regression",
        "estimator": LogisticRegression,
        "params": {
            "C": 1.0,
            "penalty": "l2",
            "solver": "lbfgs",
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": 42,
        },
    },
    "B2": {
        "name": "TF-IDF + Decision Tree",
        "estimator": DecisionTreeClassifier,
        "params": {
            "max_depth": 5,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "random_state": 42,
        },
    },
    "B3": {
        "name": "TF-IDF + Random Forest",
        "estimator": RandomForestClassifier,
        "params": {
            "n_estimators": 100,
            "max_depth": 6,
            "min_samples_split": 3,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "random_state": 42,
        },
    },
    "B4": {
        "name": "TF-IDF + Linear Support Vector Machine",
        "estimator": LinearSVC,
        "params": {
            "C": 1.0,
            "penalty": "l2",
            "loss": "squared_hinge",
            "class_weight": "balanced",
            "max_iter": 2000,
            "random_state": 42,
        },
    },
}


def build_pipeline(model_id: str) -> Pipeline:
    """Instantiate an unfitted scikit-learn Pipeline with approved TF-IDF and classifier settings."""
    cfg = MODEL_CONFIGS[model_id]
    vectorizer = TfidfVectorizer(**TFIDF_CONFIG)
    classifier = cfg["estimator"](**cfg["params"])
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def get_feature_fingerprint() -> str:
    """Return deterministic SHA-256 hash of feature extraction parameters."""
    canonical = json.dumps(TFIDF_CONFIG, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def get_model_fingerprint(model_id: str) -> str:
    """Return deterministic SHA-256 hash of estimator hyperparameters."""
    cfg = MODEL_CONFIGS[model_id]
    canonical = json.dumps(cfg["params"], sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def run_cross_validation_on_records(
    model_id: str,
    records: List[Dict[str, Any]],
    fold_manifest: Dict[str, Any],
) -> Tuple[List[ComparativeEvaluationRecord], Dict[str, Any]]:
    """
    Execute 5-fold cross-validation on supplied dataset records.

    Strict Isolation Rules:
    - Only `r['claim_text']` is passed to the feature extractor.
    - Vectorizer is fitted strictly on `train_cids`.
    - Produces exactly one out-of-fold prediction per case.
    """
    case_map = {r["case_id"]: r for r in records}
    model_name = MODEL_CONFIGS[model_id]["name"]
    feat_fp = get_feature_fingerprint()
    model_fp = get_model_fingerprint(model_id)

    out_of_fold_records: List[ComparativeEvaluationRecord] = []
    fold_summaries = {}

    for fold_id, fold_info in fold_manifest["folds"].items():
        train_cids = fold_info["train_case_ids"]
        val_cids = fold_info["val_case_ids"]

        # Feature isolation check: only extract claim_text
        X_train = [case_map[cid]["claim_text"] for cid in train_cids]
        y_train = [case_map[cid]["expected_category"] for cid in train_cids]
        X_val = [case_map[cid]["claim_text"] for cid in val_cids]
        y_val = [case_map[cid]["expected_category"] for cid in val_cids]

        pipeline = build_pipeline(model_id)

        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_time_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        val_preds = pipeline.predict(X_val)
        pred_time_ms = (time.perf_counter() - t1) * 1000.0

        per_case_time = (pred_time_ms + fit_time_ms) / max(len(val_cids), 1)

        for cid, pred, gold in zip(val_cids, val_preds, y_val):
            raw_case = case_map[cid]
            rec = ComparativeEvaluationRecord(
                baseline_id=model_id,
                baseline_name=model_name,
                case_id=cid,
                split=raw_case.get("split", "DEV"),
                scheme=raw_case.get("scheme", "UNKNOWN"),
                reference_date=raw_case.get("reference_date"),
                input_claim=raw_case.get("claim_text", ""),
                gold_verdict=gold,
                predicted_verdict=str(pred),
                execution_status="SUCCESS",
                fold_id=fold_id,
                model_configuration_fingerprint=model_fp,
                feature_configuration_fingerprint=feat_fp,
                processing_time_ms=per_case_time,
            )
            out_of_fold_records.append(rec)

        fold_metrics = compute_comparative_metrics(y_val, val_preds)
        fold_summaries[fold_id] = {
            "val_sample_count": len(val_cids),
            "accuracy": fold_metrics["accuracy"],
            "balanced_accuracy": fold_metrics["balanced_accuracy"],
            "active_macro_f1": fold_metrics["active_macro_f1"],
            "fit_time_ms": fit_time_ms,
            "pred_time_ms": pred_time_ms,
        }

    return out_of_fold_records, fold_summaries


def validate_traditional_baselines() -> Dict[str, Any]:
    """Deterministic validation on synthetic fixture data with zero actual DEV training."""
    # Synthetic fixture records
    synthetic_records = [
        {"case_id": f"SYN-{i:03d}", "claim_text": f"Sample claim text for scheme welfare subsidy payment {i}", "expected_category": cat, "split": "SYNTHETIC", "scheme": "SCHEME-A", "reference_date": "2024-01-01"}
        for i, cat in enumerate(["SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE"] * 5)
    ]
    synthetic_fold_manifest = {
        "folds": {
            "fold_0": {"train_case_ids": [f"SYN-{i:03d}" for i in range(4, 20)], "val_case_ids": [f"SYN-{i:03d}" for i in range(4)]},
            "fold_1": {"train_case_ids": [f"SYN-{i:03d}" for i in range(0, 4)] + [f"SYN-{i:03d}" for i in range(8, 20)], "val_case_ids": [f"SYN-{i:03d}" for i in range(4, 8)]},
        }
    }

    results = {}
    for mid in ["B1", "B2", "B3", "B4"]:
        oof_recs, summaries = run_cross_validation_on_records(mid, synthetic_records[:20], synthetic_fold_manifest)
        results[mid] = {
            "model_name": MODEL_CONFIGS[mid]["name"],
            "status": "VALIDATED",
            "model_fingerprint": get_model_fingerprint(mid),
            "feature_fingerprint": get_feature_fingerprint(),
            "synthetic_oof_count": len(oof_recs),
            "fold_summaries": summaries,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 10 Traditional ML Baselines Runner")
    parser.add_argument("--validate-only", action="store_true", default=True, help="Validate estimators on synthetic fixtures without fitting on DEV data.")
    parser.add_argument("--execute", action="store_true", help="Execute full 5-fold cross-validation on DEV claims (Phase 10.3 only).")
    args = parser.parse_args()

    if args.execute:
        print("[NOTICE] Full DEV execution mode is designated for Phase 10.3.")
        print("Loading DEV benchmark and fold manifest...")
        bench_file = PROJECT_ROOT / "data/evaluation/benchmark_dataset.jsonl"
        fold_file = PROJECT_ROOT / "research/reports/step_10_1_dev_fold_manifest.json"
        
        with open(bench_file, "r", encoding="utf-8") as f:
            dev_records = [json.loads(l) for l in f if l.strip() and json.loads(l).get("split") == "DEV"]
        with open(fold_file, "r", encoding="utf-8") as f:
            fold_manifest = json.load(f)

        output_dir = PROJECT_ROOT / "data/evaluation/results"
        output_dir.mkdir(parents=True, exist_ok=True)

        OUTPUT_FILENAMES = {
            "B1": "eval_dev_step_10_3_B1_logistic_regression.jsonl",
            "B2": "eval_dev_step_10_3_B2_decision_tree.jsonl",
            "B3": "eval_dev_step_10_3_B3_random_forest.jsonl",
            "B4": "eval_dev_step_10_3_B4_linear_svm.jsonl",
        }

        for mid in ["B1", "B2", "B3", "B4"]:
            print(f"Executing 5-fold CV for {mid} ({MODEL_CONFIGS[mid]['name']})...")
            oof_recs, summaries = run_cross_validation_on_records(mid, dev_records, fold_manifest)
            out_file = output_dir / OUTPUT_FILENAMES[mid]
            with open(out_file, "w", encoding="utf-8") as f:
                for r in oof_recs:
                    f.write(json.dumps(r.to_dict()) + "\n")
            print(f"  -> Wrote {len(oof_recs)} pooled OOF predictions to {out_file.name}")
    else:
        print("Executing deterministic validation on synthetic fixture data (Zero DEV training)...")
        val_res = validate_traditional_baselines()
        print(json.dumps(val_res, indent=2))
        print("\n[SUCCESS] Traditional baseline estimators and pipelines validated deterministically.")


if __name__ == "__main__":
    main()

