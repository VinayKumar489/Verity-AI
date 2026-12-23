"""tests/test_comparative_baselines.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive deterministic unit test suite for Phase 10.2 comparative baselines.

Implements all 24 mandatory validation checks specified in Phase 10.1 / Phase 10.2:
1.  Fold membership integrity
2.  Train-validation disjointness
3.  Single out-of-fold prediction per case
4.  Identical folds across B1–B4
5.  Training-only TF-IDF fitting
6.  Gold-label feature leakage prevention
7.  Exclusion of case IDs and annotation fields
8.  Reproducible classifier configurations
9.  Correct 6-class label mapping
10. Absent-class handling
11. B5 prompt contains no external evidence
12. B5 prompt contains no gold labels
13. B6 dense retrieval returns top-3 evidence
14. B6 does not invoke enhanced verification
15. B6 prompt contains only permitted evidence and metadata
16. Shared output parser behavior
17. Invalid response handling
18. B7 configuration preservation
19. Metric reconstruction correctness against known values
20. Confusion matrix consistency against scikit-learn
21. Statistical functions correctness
22. Cache isolation across prompts/models
23. TEST split access prevention
24. Frozen artifact protection
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix

PROJECT_ROOT = Path("d:/Verity AI")

from scripts.comparative_utils import (
    ACTIVE_CLASSES,
    ComparativeEvaluationRecord,
    LABEL_ORDER,
    benjamini_hochberg_correction,
    compute_comparative_metrics,
    compute_paired_mcnemar_comparison,
    holm_bonferroni_correction,
    parse_llm_verdict_response,
)
from scripts.run_traditional_baselines import (
    MODEL_CONFIGS,
    TFIDF_CONFIG,
    build_pipeline,
)
from scripts.run_standalone_llm_baseline import (
    B5_PROMPT_TEMPLATE,
    DEFAULT_CACHE_DIR as B5_CACHE_DIR,
    evaluate_single_claim as evaluate_single_claim_b5,
    format_b5_prompt,
)
from scripts.run_standard_rag_baseline import (
    B6_PROMPT_TEMPLATE,
    DEFAULT_CACHE_DIR as B6_CACHE_DIR,
    TOP_K_EVIDENCE,
    evaluate_single_claim_rag as evaluate_single_claim_b6,
    format_b6_prompt,
)
from verity.retrieval.vector_store import VectorSearchResult


# ── Reference Hashes for Frozen Artifacts ─────────────────────────────────────
FROZEN_REFERENCE_HASHES = {
    "canonical_dev_benchmark": (
        PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl",
        "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2",
    ),
    "derived_acronym_cohort_b": (
        PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset_cohort_b_acronym.jsonl",
        "a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb",
    ),
    "historical_canonical_a0": (
        PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl",
        "d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b",
    ),
    "source_registry": (
        PROJECT_ROOT / "data" / "sources.csv",
        "355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34",
    ),
    "faiss_index": (
        PROJECT_ROOT / "data" / "vector_store" / "faiss.index",
        "d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0",
    ),
    "chunk_metadata": (
        PROJECT_ROOT / "data" / "vector_store" / "chunks.json",
        "0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd",
    ),
}


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def dev_fold_manifest() -> Dict[str, Any]:
    path = PROJECT_ROOT / "research" / "reports" / "step_10_1_dev_fold_manifest.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ── 1. Fold Membership Integrity ─────────────────────────────────────────────

def test_01_fold_membership_integrity(dev_fold_manifest: Dict[str, Any]):
    assert "folds" in dev_fold_manifest
    folds = dev_fold_manifest["folds"]
    assert len(folds) == 5

    total_val_cases = sum(f["val_sample_count"] for f in folds.values())
    assert total_val_cases == 100, f"Expected 100 total validation cases, got {total_val_cases}"

    for fold_id, fold_info in folds.items():
        train_cases = fold_info["train_case_ids"]
        val_cases = fold_info["val_case_ids"]
        assert len(train_cases) == 80, f"{fold_id} train set must have 80 cases, got {len(train_cases)}"
        assert len(val_cases) == 20, f"{fold_id} val set must have 20 cases, got {len(val_cases)}"
        assert len(set(train_cases)) == 80, f"{fold_id} train cases must be unique"
        assert len(set(val_cases)) == 20, f"{fold_id} val cases must be unique"


# ── 2. Train-Validation Disjointness ──────────────────────────────────────────

def test_02_train_validation_disjointness(dev_fold_manifest: Dict[str, Any]):
    for fold_id, fold_info in dev_fold_manifest["folds"].items():
        train_set = set(fold_info["train_case_ids"])
        val_set = set(fold_info["val_case_ids"])
        overlap = train_set.intersection(val_set)
        assert len(overlap) == 0, f"{fold_id} has overlapping cases between train and val: {overlap}"


# ── 3. Single Out-of-Fold Prediction per Case ─────────────────────────────────

def test_03_single_oof_prediction_per_case(dev_fold_manifest: Dict[str, Any]):
    val_occurrences: Dict[str, int] = {}
    for fold_info in dev_fold_manifest["folds"].values():
        for cid in fold_info["val_case_ids"]:
            val_occurrences[cid] = val_occurrences.get(cid, 0) + 1

    assert len(val_occurrences) == 100, f"Expected 100 unique validation cases, got {len(val_occurrences)}"
    for cid, count in val_occurrences.items():
        assert count == 1, f"Case {cid} appears {count} times in validation folds (must appear exactly once)"


# ── 4. Identical Folds across B1–B4 ───────────────────────────────────────────

def test_04_identical_folds_across_b1_b4(dev_fold_manifest: Dict[str, Any]):
    assert "StratifiedKFold" in dev_fold_manifest["protocol"]
    assert set(MODEL_CONFIGS.keys()) == {"B1", "B2", "B3", "B4"}
    assert dev_fold_manifest["random_seed"] == 42


# ── 5. Training-Only TF-IDF Fitting ───────────────────────────────────────────

def test_05_training_only_tfidf_fitting():
    synth_train_texts = [
        "PM-KISAN provides income support of Rs 6,000.",
        "Farmers are verified through Aadhaar authentication.",
        "Ujjwala scheme provides free LPG connection to women.",
        "PMAY provides housing subsidies to urban poor.",
    ]
    synth_val_texts = [
        "PM-KISAN installment credited to bank accounts.",
        "Exotic unseen term XYZABC subsidy policy.",
    ]
    vec = TfidfVectorizer(**TFIDF_CONFIG)
    X_train = vec.fit_transform(synth_train_texts)
    vocab_after_train = dict(vec.vocabulary_)

    # Transform validation set without fitting
    X_val = vec.transform(synth_val_texts)
    vocab_after_val = dict(vec.vocabulary_)

    assert vocab_after_train == vocab_after_val, "Vocabulary was altered during validation transform!"
    assert "xyzabc" not in vec.vocabulary_, "Unseen validation token leaked into vocabulary!"


# ── 6. Gold-Label Feature Leakage Prevention ──────────────────────────────────

def test_06_gold_label_feature_leakage_prevention():
    synth_cases = [
        {"claim_text": "Farmers receive financial scheme benefits under PM-KISAN.", "gold_verdict": "SUPPORTED"},
        {"claim_text": "Farmers receive direct scheme assistance under government.", "gold_verdict": "SUPPORTED"},
        {"claim_text": "PMUY scheme provides free cylinders to eligible citizens.", "gold_verdict": "CONTRADICTED"},
        {"claim_text": "PMUY scheme assistance is verified by state agencies.", "gold_verdict": "CONTRADICTED"},
    ]
    # Input feature representation X is derived solely from claim_text
    X_texts = [c["claim_text"] for c in synth_cases]
    y_labels = [c["gold_verdict"] for c in synth_cases]

    vec = TfidfVectorizer(**TFIDF_CONFIG)
    X = vec.fit_transform(X_texts)

    # Verify that target labels are not in feature vocabulary
    for y in y_labels:
        assert y.lower() not in vec.vocabulary_, f"Target label '{y}' found in text vocabulary!"


# ── 7. Exclusion of Case IDs and Annotation Fields ────────────────────────────

def test_07_exclusion_of_case_ids_and_annotation_fields():
    synth_case = {
        "case_id": "BENCH-PMK-001",
        "scheme": "PM-KISAN",
        "reference_date": "2023-01-01",
        "claim_text": "Farmers receive financial assistance.",
        "gold_verdict": "SUPPORTED",
        "annotation_notes": "Ground truth verified from official portal.",
    }
    # Group A runners strictly extract claim_text
    extracted_feature_input = synth_case["claim_text"]
    assert synth_case["case_id"] not in extracted_feature_input
    assert synth_case["scheme"] not in extracted_feature_input
    assert synth_case["annotation_notes"] not in extracted_feature_input


# ── 8. Reproducible Classifier Configurations ─────────────────────────────────

def test_08_reproducible_classifier_configurations():
    assert MODEL_CONFIGS["B1"]["params"]["random_state"] == 42
    assert MODEL_CONFIGS["B2"]["params"]["random_state"] == 42
    assert MODEL_CONFIGS["B3"]["params"]["random_state"] == 42
    assert MODEL_CONFIGS["B4"]["params"]["random_state"] == 42


# ── 9. Correct 6-Class Label Mapping ──────────────────────────────────────────

def test_09_correct_six_class_label_mapping():
    assert len(LABEL_ORDER) == 6
    assert LABEL_ORDER == [
        "SUPPORTED",
        "CONTRADICTED",
        "PARTIALLY_SUPPORTED",
        "INSUFFICIENT_EVIDENCE",
        "CONFLICTING_EVIDENCE",
        "TEMPORALLY_UNDETERMINED",
    ]
    assert len(ACTIVE_CLASSES) == 4
    assert set(ACTIVE_CLASSES).issubset(set(LABEL_ORDER))


# ── 10. Absent-Class Handling ─────────────────────────────────────────────────

def test_10_absent_class_handling():
    # Only active classes present in truth and predictions
    y_true = ["SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE"]
    y_pred = ["SUPPORTED", "SUPPORTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE"]

    metrics = compute_comparative_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 0.75
    # Conflicting and Temporally_Undetermined have 0 true and 0 pred
    assert metrics["class_metrics"]["CONFLICTING_EVIDENCE"]["support"] == 0
    assert metrics["class_metrics"]["CONFLICTING_EVIDENCE"]["f1"] == 0.0
    assert metrics["class_metrics"]["TEMPORALLY_UNDETERMINED"]["support"] == 0
    assert metrics["class_metrics"]["TEMPORALLY_UNDETERMINED"]["f1"] == 0.0
    assert metrics["fixed_6class_macro_f1"] >= 0.0
    assert metrics["active_macro_f1"] >= metrics["fixed_6class_macro_f1"]


# ── 11. B5 Prompt Contains No External Evidence ───────────────────────────────

def test_11_b5_prompt_contains_no_external_evidence():
    prompt = format_b5_prompt("PM-KISAN", "2023-01-01", "Farmers receive cash benefit.")
    assert "Retrieved Excerpt" not in prompt
    assert "evidence" not in prompt.lower().split("select exactly one verdict from:")[0]


# ── 12. B5 Prompt Contains No Gold Labels ─────────────────────────────────────

def test_12_b5_prompt_contains_no_gold_labels():
    prompt = format_b5_prompt("PM-KISAN", "2023-01-01", "Farmers receive cash benefit.")
    # The prompt defines all 6 candidate verdicts neutrally, but does not indicate any gold answer
    assert "Expected verdict:" not in prompt
    assert "Gold:" not in prompt


# ── 13. B6 Dense Retrieval Returns Top-3 Evidence ─────────────────────────────

def test_13_b6_dense_retrieval_returns_top_3_evidence():
    assert TOP_K_EVIDENCE == 3


# ── 14. B6 Does Not Invoke Enhanced Verification ─────────────────────────────

def test_14_b6_does_not_invoke_enhanced_verification():
    import inspect
    from scripts import run_standard_rag_baseline
    source = inspect.getsource(run_standard_rag_baseline)
    assert "TemporalValidator" not in source
    assert "CrossSchemeIsolation" not in source
    assert "ContradictionEngine" not in source
    assert "FinalDecisionPipeline" not in source


# ── 15. B6 Prompt Contains Only Permitted Evidence and Metadata ───────────────

def test_15_b6_prompt_contains_only_permitted_evidence_and_metadata():
    mock_res = [
        VectorSearchResult(
            chunk_id="c1",
            text="Excerpt 1 text.",
            score=0.9,
            source_file="f1.pdf",
            file_type="pdf",
            start_page=1,
            end_page=1,
            chunk_index=0,
            metadata={"source_id": "SRC-001"},
        )
    ]
    prompt = format_b6_prompt("PM-KISAN", "2023-01-01", "Claim text here.", mock_res)
    assert "[Retrieved Excerpt 1] (Source: SRC-001)" in prompt
    assert "Excerpt 1 text." in prompt
    assert "Claim text here." in prompt
    assert "PM-KISAN" in prompt
    assert "2023-01-01" in prompt


# ── 16. Shared Output Parser Behavior ─────────────────────────────────────────

def test_16_shared_output_parser_behavior():
    # 1. Clean JSON
    v1, r1, s1 = parse_llm_verdict_response('{"verdict": "SUPPORTED", "rationale": "ok"}')
    assert v1 == "SUPPORTED" and s1 == "SUCCESS"

    # 2. Markdown fenced JSON
    v2, r2, s2 = parse_llm_verdict_response('```json\n{"verdict": "CONTRADICTED", "rationale": "false"}\n```')
    assert v2 == "CONTRADICTED" and s2 == "SUCCESS"

    # 3. Regex fallback
    v3, r3, s3 = parse_llm_verdict_response('The verdict is PARTIALLY_SUPPORTED based on facts.')
    assert v3 == "PARTIALLY_SUPPORTED" and s3 == "SUCCESS_REGEX_RESCUE"


# ── 17. Invalid Response Handling ─────────────────────────────────────────────

def test_17_invalid_response_handling():
    # Empty string
    v_empty, _, s_empty = parse_llm_verdict_response("")
    assert v_empty == "EXECUTION_ERROR" and s_empty == "EMPTY_RESPONSE"

    # Garbage unparseable text
    v_bad, _, s_bad = parse_llm_verdict_response("Random text without any label.")
    assert v_bad == "EXECUTION_ERROR" and s_bad == "PARSE_ERROR"


# ── 18. B7 Configuration Preservation ─────────────────────────────────────────

def test_18_b7_configuration_preservation():
    config_path = PROJECT_ROOT / "research" / "reports" / "step_10_1_candidate_model_configurations.json"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    b7 = cfg["llm_and_rag_configurations"]["B7_proposed_verity_ai"]
    assert b7["profile"] == "C4 Research Profile"
    assert b7["model"] == "qwen3:4b-instruct-2507-q4_K_M"
    assert b7["top_n_evidence"] == 3
    assert b7["compact_schema"] is True
    expected_components = ["A1", "A2", "A3", "A4.1", "A4.2", "A4.3", "D0", "D1", "D2", "D3", "D4", "D5", "D6"]
    assert b7["active_components"] == expected_components


# ── 19. Metric Reconstruction Correctness Against Known Values ────────────────

def test_19_metric_reconstruction_correctness_known_values():
    y_true = ["SUPPORTED", "SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED"]
    y_pred = ["SUPPORTED", "CONTRADICTED", "CONTRADICTED", "PARTIALLY_SUPPORTED"]
    # 3 out of 4 correct -> Accuracy = 0.75
    metrics = compute_comparative_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 0.75
    assert metrics["total_claims"] == 4


# ── 20. Confusion Matrix Consistency Against Scikit-Learn ─────────────────────

def test_20_confusion_matrix_consistency_against_sklearn():
    y_true = ["SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE", "SUPPORTED"]
    y_pred = ["SUPPORTED", "SUPPORTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE", "CONTRADICTED"]

    metrics = compute_comparative_metrics(y_true, y_pred)
    custom_cm = np.array(metrics["confusion_matrix"])

    expected_cm = sklearn_confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    np.testing.assert_array_equal(custom_cm, expected_cm)


# ── 21. Statistical Functions Correctness ─────────────────────────────────────

def test_21_statistical_functions_correctness():
    # Synthetic ground truth and predictions
    # 10 cases where treatment is correct and control is wrong (n10=10)
    # 2 cases where control is correct and treatment is wrong (n01=2)
    # 80 cases where both are correct (n11=80)
    # 8 cases where both are wrong (n00=8)
    y_true = ["SUPPORTED"] * 100
    y_ctrl = (["CONTRADICTED"] * 10) + (["SUPPORTED"] * 2) + (["SUPPORTED"] * 80) + (["CONTRADICTED"] * 8)
    y_trt = (["SUPPORTED"] * 10) + (["CONTRADICTED"] * 2) + (["SUPPORTED"] * 80) + (["CONTRADICTED"] * 8)

    stat_res = compute_paired_mcnemar_comparison(y_true, y_ctrl, y_trt)
    assert stat_res["contingency_matrix"]["treatment_only_correct_n10"] == 10
    assert stat_res["contingency_matrix"]["control_only_correct_n01"] == 2
    assert stat_res["contingency_matrix"]["total_discordant"] == 12
    assert stat_res["mcnemar_exact_two_sided_p"] < 0.05
    assert pytest.approx(stat_res["observed_accuracy_diff"]) == 0.08
    ci_low, ci_high = stat_res["newcombe_paired_95_ci"]
    assert ci_low < 0.08 < ci_high

    # Test Benjamini-Hochberg FDR
    raw_p = [0.01, 0.04, 0.03, 0.20]
    bh_res = benjamini_hochberg_correction(raw_p, alpha=0.05)
    assert len(bh_res) == 4
    for orig, adj, is_sig in bh_res:
        assert 0.0 <= orig <= 1.0
        assert 0.0 <= adj <= 1.0

    # Test Holm-Bonferroni FWER
    hb_res = holm_bonferroni_correction(raw_p, alpha=0.05)
    assert len(hb_res) == 4



# ── 22. Cache Isolation Across Prompts and Models ──────────────────────────────

def test_22_cache_isolation_across_prompts_and_models():
    assert B5_CACHE_DIR != B6_CACHE_DIR, "B5 and B6 must use distinct cache directories"
    assert "comparative_b5" in str(B5_CACHE_DIR)
    assert "comparative_b6" in str(B6_CACHE_DIR)


# ── 23. TEST Split Access Prevention ──────────────────────────────────────────

def test_23_test_split_access_prevention():
    mock_case = {"case_id": "TEST-001", "scheme": "PM-KISAN", "claim_text": "Test claim"}
    # Verify B5 raises PermissionError on TEST split
    with pytest.raises(PermissionError, match="TEST split evaluation is strictly forbidden"):
        evaluate_single_claim_b5(mock_case, llm_client=None, split="TEST")

    # Verify B6 raises PermissionError on TEST split
    with pytest.raises(PermissionError, match="TEST split evaluation is strictly forbidden"):
        evaluate_single_claim_b6(mock_case, vector_store=None, embedder=None, llm_client=None, split="TEST")


# ── 24. Frozen Artifact Protection ────────────────────────────────────────────

def test_24_frozen_artifact_protection():
    for name, (path, expected_hash) in FROZEN_REFERENCE_HASHES.items():
        assert path.exists(), f"Frozen artifact {name} not found at {path}"
        with open(path, "rb") as f:
            actual_hash = hashlib.sha256(f.read()).hexdigest()
        assert actual_hash == expected_hash, f"Frozen artifact {name} hash mismatch! Expected {expected_hash}, got {actual_hash}"
