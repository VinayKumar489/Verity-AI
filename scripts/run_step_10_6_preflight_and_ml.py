"""scripts/run_step_10_6_preflight_and_ml.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.6:
1. TEST dataset integrity verification (100 TEST claims).
2. Prospective DEV/TEST leakage assessment.
3. Traditional ML (B1-B4) final fit on all 100 DEV claims and prediction on 100 TEST claims
   (preserving predict_proba / decision_function scores).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path("d:/Verity AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.comparative_utils import LABEL_ORDER
from scripts.run_traditional_baselines import MODEL_CONFIGS, build_pipeline

REPORTS_DIR = PROJECT_ROOT / "research" / "reports"
RESULTS_DIR = PROJECT_ROOT / "data" / "evaluation" / "results"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TEST_OUT = {
    "B1": RESULTS_DIR / "eval_test_step_10_6_B1_logistic_regression.jsonl",
    "B2": RESULTS_DIR / "eval_test_step_10_6_B2_decision_tree.jsonl",
    "B3": RESULTS_DIR / "eval_test_step_10_6_B3_random_forest.jsonl",
    "B4": RESULTS_DIR / "eval_test_step_10_6_B4_linear_svm.jsonl",
}


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def main() -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    ds_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    ds_sha = hashlib.sha256(ds_path.read_bytes()).hexdigest()

    all_rows = [json.loads(l) for l in open(ds_path, "r", encoding="utf-8") if l.strip()]
    dev_rows = [r for r in all_rows if r.get("split") == "DEV"]
    test_rows = [r for r in all_rows if r.get("split") == "TEST"]

    # 1. TEST integrity
    test_ids = [r["case_id"] for r in test_rows]
    req_fields = ["case_id", "scheme", "claim_text", "reference_date", "expected_category", "split"]
    missing_fields = sum(1 for r in test_rows if any(not r.get(k) for k in req_fields))
    invalid_labels = [r["expected_category"] for r in test_rows if r["expected_category"] not in LABEL_ORDER]

    test_integrity = {
        "generated_at": now_iso,
        "dataset_path": str(ds_path.relative_to(PROJECT_ROOT)),
        "dataset_sha256": ds_sha,
        "total_dataset_records": len(all_rows),
        "dev_count": len(dev_rows),
        "test_count": len(test_rows),
        "unique_test_case_ids": len(set(test_ids)) == len(test_rows),
        "dev_test_id_disjoint": len(set(r["case_id"] for r in dev_rows) & set(test_ids)) == 0,
        "missing_required_fields_count": missing_fields,
        "invalid_taxonomy_labels_count": len(invalid_labels),
        "test_class_distribution": dict(Counter(r["expected_category"] for r in test_rows)),
        "test_scheme_distribution": dict(Counter(r["scheme"] for r in test_rows)),
        "dev_class_distribution": dict(Counter(r["expected_category"] for r in dev_rows)),
    }
    with open(REPORTS_DIR / "step_10_6_test_dataset_integrity.json", "w", encoding="utf-8") as f:
        json.dump(test_integrity, f, indent=2)
    print("TEST integrity:", test_integrity["test_count"], "claims | classes:", test_integrity["test_class_distribution"])

    # 2. Leakage assessment
    dev_texts = [r["claim_text"] for r in dev_rows]
    test_texts = [r["claim_text"] for r in test_rows]
    dev_norm = {norm_text(t): r["case_id"] for r, t in zip(dev_rows, dev_texts)}
    exact_dups = [r["case_id"] for r, t in zip(test_rows, test_texts) if t in set(dev_texts)]
    norm_dups = [r["case_id"] for r, t in zip(test_rows, test_texts) if norm_text(t) in dev_norm]

    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    m_dev = vec.fit_transform(dev_texts)
    m_test = vec.transform(test_texts)
    sim = cosine_similarity(m_test, m_dev)
    near_dups = []
    for i, r_t in enumerate(test_rows):
        j = int(np.argmax(sim[i]))
        max_s = float(sim[i, j])
        if max_s >= 0.85:
            near_dups.append({"test_id": r_t["case_id"], "dev_id": dev_rows[j]["case_id"], "cosine_sim": round(max_s, 4)})

    dev_srcs = set(s for r in dev_rows for s in r.get("gold_source_ids", []))
    test_srcs = set(s for r in test_rows for s in r.get("gold_source_ids", []))
    shared_srcs = sorted(dev_srcs & test_srcs)

    leakage = {
        "generated_at": now_iso,
        "exact_duplicate_claims_count": len(exact_dups),
        "normalized_duplicate_claims_count": len(norm_dups),
        "near_duplicate_claims_ge_085_count": len(near_dups),
        "near_duplicate_pairs": near_dups,
        "max_dev_test_tfidf_cosine": round(float(np.max(sim)), 4),
        "shared_official_source_documents_count": len(shared_srcs),
        "shared_official_source_documents": shared_srcs,
        "distinction_note": "Shared official government source documents reflect evaluating the same 5 Indian welfare schemes against the same statutory corpus, not claim-level leakage.",
        "material_contamination_detected": len(exact_dups) > 0 or len(norm_dups) > 0,
    }
    with open(REPORTS_DIR / "step_10_6_leakage_assessment.json", "w", encoding="utf-8") as f:
        json.dump(leakage, f, indent=2)
    print("Leakage audit: exact=", len(exact_dups), "norm=", len(norm_dups), "near(>=0.85)=", len(near_dups), "max_cos=", leakage["max_dev_test_tfidf_cosine"])

    # 3. Fit B1-B4 on all 100 DEV claims, predict 100 TEST claims
    X_dev = [r["claim_text"] for r in dev_rows]
    y_dev = [r["expected_category"] for r in dev_rows]
    X_test = [r["claim_text"] for r in test_rows]

    ml_timings = {}
    for sid in ["B1", "B2", "B3", "B4"]:
        t_fit0 = time.perf_counter()
        pipe = build_pipeline(sid)
        pipe.fit(X_dev, y_dev)
        fit_ms = (time.perf_counter() - t_fit0) * 1000.0

        t_pred0 = time.perf_counter()
        preds = pipe.predict(X_test)
        classes = [str(c) for c in pipe.classes_]
        if hasattr(pipe, "predict_proba"):
            scores = pipe.predict_proba(X_test).tolist()
            score_type = "predict_proba"
        elif hasattr(pipe, "decision_function"):
            scores = pipe.decision_function(X_test).tolist()
            score_type = "decision_function"
        else:
            scores = [None] * len(X_test)
            score_type = "none"
        pred_ms = (time.perf_counter() - t_pred0) * 1000.0

        out_path = TEST_OUT[sid]
        with open(out_path, "w", encoding="utf-8") as f:
            for case, pred, sc in zip(test_rows, preds, scores):
                rec = {
                    "baseline_id": sid,
                    "baseline_name": MODEL_CONFIGS[sid]["name"],
                    "case_id": case["case_id"],
                    "split": "TEST",
                    "scheme": case["scheme"],
                    "reference_date": case["reference_date"],
                    "input_claim": case["claim_text"],
                    "gold_verdict": case["expected_category"],
                    "predicted_verdict": str(pred),
                    "execution_status": "SUCCESS",
                    "score_type": score_type,
                    "class_order": classes,
                    "prediction_scores": sc,
                    "processing_time_ms": round(pred_ms / len(test_rows), 4),
                    "fit_time_ms": round(fit_ms, 2),
                }
                f.write(json.dumps(rec) + "\n")
        acc = sum(1 for c, p in zip(test_rows, preds) if str(p) == c["expected_category"]) / len(test_rows)
        ml_timings[sid] = {"fit_ms": round(fit_ms, 2), "predict_ms": round(pred_ms, 2), "test_accuracy": round(acc, 4)}
        print(f"{sid} ({MODEL_CONFIGS[sid]['name']}): TEST acc={acc*100:.1f}%, fit={fit_ms:.1f}ms, pred={pred_ms:.1f}ms")

    with open(REPORTS_DIR / "step_10_6_ml_timings.json", "w", encoding="utf-8") as f:
        json.dump(ml_timings, f, indent=2)


if __name__ == "__main__":
    main()
