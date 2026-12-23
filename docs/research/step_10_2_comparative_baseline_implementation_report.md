# Verity AI — Step 10.2: Controlled Comparative Baseline Implementation and Deterministic Validation Report

**Date:** 2026-11-25  
**Author:** Senior Machine Learning Engineer, NLP Classification Specialist, RAG Systems Engineer, Statistical Evaluation Engineer, and Reproducibility Auditor  
**Phase:** 10.2  
**Status:** COMPLETE & FROZEN  
**Overall Readiness Verdict:** **READY WITH DOCUMENTED LIMITATIONS**  

---

## 1. Executive Summary and Readiness Verdict

In accordance with the approved Phase 10.1 experimental design (`docs/research/step_10_1_comparative_baseline_experimental_design.md`), Phase 10.2 has successfully implemented, unit-tested, and deterministically validated the complete comparative evaluation framework across all seven approved baseline systems:
- **Group A (Traditional Supervised Classifiers):** B1 (Logistic Regression), B2 (Decision Tree), B3 (Random Forest), B4 (Linear SVM).
- **Group B (LLM, Standard RAG, and Verity AI):** B5 (Standalone Qwen3-4B), B6 (Standard Unconstrained RAG), B7 (Proposed Verity AI C4 Architecture).

### 1.1 Strict Experimental Boundary Compliance
- **DEV Model Fits:** **0** (No supervised classifiers were trained or fitted on canonical DEV claims; only synthetic fixtures were used for deterministic unit tests).
- **Live LLM Inference Calls:** **0** (Zero live calls to Ollama, Gemini, Groq, or external inference APIs).
- **TEST Split Records Accessed:** **0** (Zero access, inspection, or processing of TEST split claims or labels).
- **Frozen Reference Artifact Integrity:** **6 of 6 verified with 100% bitwise SHA-256 match**.
- **Test Suite Results:** **24 dedicated baseline validation tests PASSED**; **150 ingestion regression tests PASSED** (174 total passed, 0 failed, 0 skipped).

### 1.2 Baseline-Specific Readiness Verdicts
| Baseline ID | System Name | Architectural Class | Phase 10.2 Status | Readiness Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **B1** | TF-IDF + Logistic Regression | Traditional Supervised (Group A) | Deterministically Validated | **READY WITH DOCUMENTED LIMITATIONS** |
| **B2** | TF-IDF + Decision Tree | Traditional Supervised (Group A) | Deterministically Validated | **READY WITH DOCUMENTED LIMITATIONS** |
| **B3** | TF-IDF + Random Forest | Traditional Supervised (Group A) | Deterministically Validated | **READY WITH DOCUMENTED LIMITATIONS** |
| **B4** | TF-IDF + Linear Support Vector Machine | Traditional Supervised (Group A) | Deterministically Validated | **READY WITH DOCUMENTED LIMITATIONS** |
| **B5** | Standalone Qwen3-4B | Zero-Shot Parametric LLM (Group B) | Deterministically Validated | **READY FOR DEV INFERENCE** |
| **B6** | Standard RAG | Unconstrained Dense RAG (Group B) | Deterministically Validated | **READY FOR DEV INFERENCE** |
| **B7** | Proposed Verity AI Architecture | Multi-Stage Pipeline (C4 Profile) | Configuration Preserved | **READY FOR DEV INFERENCE** |

**Overall Recommendation:** Proceed directly to **Phase 10.3: Controlled Comparative Baseline Execution and Statistical Reconciliation**.

---

## 2. Group A Implementation: Traditional Supervised Classifiers (B1–B4)

The Group A baseline runner (`scripts/run_traditional_baselines.py`) implements 5-fold stratified cross-validation over the canonical DEV benchmark using scikit-learn 1.7.2.

### 2.1 Feature Extraction Pipeline
- **Vectorizer:** `sklearn.feature_extraction.text.TfidfVectorizer`
- **Parameters:** `lowercase=True`, `strip_accents='unicode'`, `ngram_range=(1, 2)`, `min_df=2`, `max_features=500`, `sublinear_tf=True`, `norm='l2'`.
- **Feature Fingerprint:** `8db30f3c5b967a14`
- **Strict Leakage Prevention:**
  - Feature extraction is strictly restricted to `claim_text`.
  - `case_id`, `scheme`, `reference_date`, `gold_verdict`, and annotation metadata are strictly excluded from estimator inputs.
  - Vectorizer is fitted strictly on the 80 training claims of each fold; validation claims (20 cases) are transformed without vocabulary updates.

### 2.2 Estimator Hyperparameters & Fingerprints
1. **B1 — Logistic Regression:**
   - Configuration: `LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', class_weight='balanced', max_iter=1000, random_state=42)`
   - Fingerprint: `e30e167664879fe6`
2. **B2 — Decision Tree:**
   - Configuration: `DecisionTreeClassifier(max_depth=5, min_samples_split=4, min_samples_leaf=2, class_weight='balanced', random_state=42)`
   - Fingerprint: `efcb710b80614a51`
3. **B3 — Random Forest:**
   - Configuration: `RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_split=3, min_samples_leaf=2, max_features='sqrt', class_weight='balanced', random_state=42)`
   - Fingerprint: `00c732c52402ff71`
4. **B4 — Linear Support Vector Machine:**
   - Configuration: `LinearSVC(C=1.0, penalty='l2', loss='squared_hinge', class_weight='balanced', max_iter=2000, random_state=42)`
   - Fingerprint: `1fbdafc96d5b94f6`

---

## 3. Group B Implementation: LLM, Standard RAG, and Verity AI (B5–B7)

### 3.1 B5: Standalone Qwen3-4B Baseline Runner
- **Script:** `scripts/run_standalone_llm_baseline.py`
- **Model Engine:** Local Ollama `qwen3:4b-instruct-2507-q4_K_M` (Digest: `0edcdef34593`, 2.5 GB).
- **Generation Parameters:** `temperature=0.0`, `max_output_tokens=4096`, `timeout=240.0`, `max_retries=0`.
- **Cache Directory:** `cache/comparative_b5` (isolated from standard RAG and Verity AI caches).
- **Prompt Architecture:** Structured zero-shot prompt providing `scheme`, `reference_date`, and `claim_text`. Excludes all retrieved evidence, external documents, and gold labels.
- **Prompt Template Fingerprint:** `6a673901fab5542d591aca8bced0c3fd9b2266efe63828b82816c07bdc683d59`

### 3.2 B6: Standard RAG Baseline Runner
- **Script:** `scripts/run_standard_rag_baseline.py`
- **Retrieval Infrastructure:** FAISS `IndexFlatIP` over the frozen 1,114-chunk corpus using `intfloat/multilingual-e5-small` (384 dimensions).
- **Query Formulation:** Plain claim text prefixed with `"query: "`.
- **Retrieval Capacity:** Top 3 passages ranked by unconstrained dense cosine similarity.
- **Excluded Mechanisms:**
  - No query scheme prepending or scheme isolation (A2).
  - No negative query formulation.
  - No temporal retrieval filtering against reference dates (A1).
  - No runtime scheme alias normalization (A4.1).
  - No temporal metadata fallback (A4.2).
  - No multi-stage verification pipeline (D0–D8).
- **Cache Directory:** `cache/comparative_b6` (isolated).
- **Prompt Template Fingerprint:** `ca11bd886ccd68b97c88ccd2bb3e902edae8b3048416c8b0fd21fb38f9af7e81`

### 3.3 B7: Proposed Verity AI Verification Architecture
- **Configuration Profile:** C4 Research Profile.
- **Active Components:** A1 (Temporal Retrieval Filtering), A2 (Cross-Scheme Isolation), A3 (Phase-Aware Contradiction), A4.1 (Runtime Alias Normalization), A4.2 (Temporal Metadata Fallback), A4.3 (Ingestion Canonicalization), D0 (Statutory Rules), and D1–D8 verification pipeline.
- **Historical Canonical Result:** Accuracy: **61.00%**, Balanced Accuracy: **64.49%**, Active Macro F1: **0.5371**, Fixed 6-Class Macro F1: **0.3580**, Weighted F1: **0.6228**.
- **Execution Mode for Phase 10.3:** Controlled matched-sample re-execution on canonical DEV benchmark alongside B5 and B6.

---

## 4. Fold Partition Integrity and Policy-Family Leakage Audit

### 4.1 Fold Integrity Verification
The partition manifest `research/reports/step_10_1_dev_fold_manifest.json` was audited:
- **Total Claims:** Exactly 100 unique canonical DEV claims.
- **Partition:** 5 stratified folds (`fold_0` through `fold_4`).
- **Fold Slices:** Exactly 80 training claims and 20 validation claims per fold.
- **Train-Validation Disjointness:** Verified 100% disjoint ($S_{\text{train}} \cap S_{\text{val}} = \emptyset$ for all 5 folds).
- **Out-of-Fold Coverage:** Exactly 1 out-of-fold validation prediction per claim across the 5 folds ($\sum_{k=0}^4 |S_{\text{val}}^{(k)}| = 100$).
- **Active Class Representation:** All 4 active classes (`SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`) are present in every training fold.

### 4.2 Policy-Family Leakage Assessment
- **Duplicate Claims:** 0 duplicate claims across all 100 benchmark items.
- **Pairwise Lexical Overlap:** Computed across all $\binom{100}{2} = 4,950$ claim pairs using token-level Jaccard similarity.
  - Maximum pairwise Jaccard similarity: **0.5526** (`BENCH-JAY-003` vs `BENCH-JAY-006`).
  - Claim pairs with Jaccard similarity $\ge 0.70$: **0**.
  - Claim pairs with Jaccard similarity $\ge 0.80$: **0**.
- **Methodological Assessment:** Standard 5-fold Stratified CV is methodologically defensible. Claims within the same scheme represent distinct policy parameters and provisions rather than syntactic permutations.

---

## 5. Missing-Class Limitations and Dual Metric Reporting Protocol

### 5.1 The 4-Class Training vs 6-Class Evaluation Reality
- The canonical DEV split contains only 4 gold-supported classes (`SUPPORTED`: 54, `CONTRADICTED`: 31, `INSUFFICIENT_EVIDENCE`: 9, `PARTIALLY_SUPPORTED`: 6).
- Two classes (`CONFLICTING_EVIDENCE` and `TEMPORALLY_UNDETERMINED`) have 0 training examples on DEV.
- Ordinary supervised classifiers (B1–B4) can only predict classes present in their training data. Predicted counts for the two absent classes are strictly 0.

### 5.2 Mandatory Dual Metric Reporting
1. **Active 4-Class Macro F1:**
   $$\text{Macro } F_1^{(\text{active})} = \frac{1}{4} \sum_{c \in \text{ACTIVE}} F_1(c)$$
   Evaluates discrimination performance across the classes with non-zero support in DEV ground truth.
2. **Fixed 6-Class Macro F1:**
   $$\text{Macro } F_1^{(\text{fixed})} = \frac{1}{6} \left( \sum_{c \in \text{ACTIVE}} F_1(c) + 0.0 + 0.0 \right)$$
   Directly evaluates against the full 6-class Verity AI ontology, where precision, recall, and F1 for absent classes are assigned 0.0.

---

## 6. Deterministic Unit and Regression Validation Results

### 6.1 Dedicated Comparative Baseline Test Suite (`tests/test_comparative_baselines.py`)
All 24 mandatory checks specified in Section 14 were implemented and verified using synthetic fixture data:

| Check # | Validation Criterion | Test Function | Result |
| :---: | :--- | :--- | :---: |
| 1 | Fold membership integrity (80 train / 20 val, 0 overlap) | `test_01_fold_membership_integrity` | **PASSED** |
| 2 | Train-validation disjointness (empty intersection) | `test_02_train_validation_disjointness` | **PASSED** |
| 3 | Single out-of-fold prediction per case across folds | `test_03_single_oof_prediction_per_case` | **PASSED** |
| 4 | Identical folds across B1–B4 | `test_04_identical_folds_across_b1_b4` | **PASSED** |
| 5 | Training-only TF-IDF fitting (vocab invariant to val) | `test_05_training_only_tfidf_fitting` | **PASSED** |
| 6 | Gold-label feature leakage prevention | `test_06_gold_label_feature_leakage_prevention` | **PASSED** |
| 7 | Exclusion of case IDs and annotation fields from inputs | `test_07_exclusion_of_case_ids_and_annotation_fields` | **PASSED** |
| 8 | Reproducible classifier configurations (seed=42) | `test_08_reproducible_classifier_configurations` | **PASSED** |
| 9 | Correct 6-class label mapping | `test_09_correct_six_class_label_mapping` | **PASSED** |
| 10 | Absent-class handling without ZeroDivisionError | `test_10_absent_class_handling` | **PASSED** |
| 11 | B5 prompt contains no external evidence | `test_11_b5_prompt_contains_no_external_evidence` | **PASSED** |
| 12 | B5 prompt contains no gold labels | `test_12_b5_prompt_contains_no_gold_labels` | **PASSED** |
| 13 | B6 dense retrieval returns top-3 evidence | `test_13_b6_dense_retrieval_returns_top_3_evidence` | **PASSED** |
| 14 | B6 does not invoke enhanced verification mechanisms | `test_14_b6_does_not_invoke_enhanced_verification` | **PASSED** |
| 15 | B6 prompt contains only permitted evidence and metadata | `test_15_b6_prompt_contains_only_permitted_evidence_and_metadata` | **PASSED** |
| 16 | Shared output parser behavior (JSON, markdown, regex rescue) | `test_16_shared_output_parser_behavior` | **PASSED** |
| 17 | Invalid response handling (`EXECUTION_ERROR` recorded) | `test_17_invalid_response_handling` | **PASSED** |
| 18 | B7 configuration preservation (C4 profile active components) | `test_18_b7_configuration_preservation` | **PASSED** |
| 19 | Metric reconstruction correctness against known values | `test_19_metric_reconstruction_correctness_known_values` | **PASSED** |
| 20 | Confusion matrix consistency against scikit-learn | `test_20_confusion_matrix_consistency_against_sklearn` | **PASSED** |
| 21 | Statistical functions correctness (McNemar, Newcombe, BH FDR) | `test_21_statistical_functions_correctness` | **PASSED** |
| 22 | Cache isolation across prompts and models | `test_22_cache_isolation_across_prompts_and_models` | **PASSED** |
| 23 | TEST split access prevention (`PermissionError` on TEST) | `test_23_test_split_access_prevention` | **PASSED** |
| 24 | Frozen artifact protection (SHA-256 validation) | `test_24_frozen_artifact_protection` | **PASSED** |

### 6.2 Ingestion Regression Test Suite
- `tests/test_metadata.py`: **54 passed**
- `tests/test_chunker.py`: **61 passed**
- `tests/test_loader.py`: **35 passed**
- **Total Ingestion Tests:** **150 passed, 0 failed, 0 skipped**.
- **Grand Total Across All Suites:** **174 passed, 0 failed, 0 skipped**.

---

## 7. Frozen Reference Artifact Pre- and Post-Step Integrity Verification

Bitwise SHA-256 hashes of all six reference artifacts were computed before and after Phase 10.2:

| Reference Artifact | File Path | Expected SHA-256 Hash | Post-Validation SHA-256 Hash | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Canonical DEV Benchmark** | `data/evaluation/benchmark_dataset.jsonl` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | **100% MATCH** |
| **Derived Acronym Cohort B** | `data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl` | `a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb` | `a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb` | **100% MATCH** |
| **Historical Canonical A0** | `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl` | `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b` | `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b` | **100% MATCH** |
| **Source Registry** | `data/sources.csv` | `355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34` | `355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34` | **100% MATCH** |
| **FAISS Vector Store** | `data/vector_store/faiss.index` | `d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0` | `d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0` | **100% MATCH** |
| **Chunk Metadata** | `data/vector_store/chunks.json` | `0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd` | `0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd` | **100% MATCH** |

---

## 8. Machine-Readable Manifests Generated

The following six authoritative JSON manifests were produced in `research/reports/`:
1. `research/reports/step_10_2_implementation_manifest.json`: Implementation and audit metadata.
2. `research/reports/step_10_2_fold_integrity_validation.json`: Fold partition integrity and Jaccard leakage metrics.
3. `research/reports/step_10_2_baseline_configuration_manifest.json`: Exact hyperparameters and fingerprints for B1–B7.
4. `research/reports/step_10_2_prompt_manifest.json`: Prompts, variable definitions, and SHA-256 template fingerprints.
5. `research/reports/step_10_2_comparative_execution_plan.json`: Step-by-step Phase 10.3 execution and statistical testing plan.
6. `research/reports/step_10_2_test_validation_results.json`: Full 24-check validation test report.

---

## 9. Phase 10.3 Execution Plan and Commands

The execution framework is fully prepared for Phase 10.3 with the following commands:

```powershell
# 1. Execute Group A Traditional Supervised 5-Fold Cross-Validation (B1–B4)
python scripts/run_traditional_baselines.py --execute

# 2. Execute B5 Standalone Qwen3-4B on Canonical DEV
python scripts/run_standalone_llm_baseline.py --execute

# 3. Execute B6 Standard RAG on Canonical DEV
python scripts/run_standard_rag_baseline.py --execute

# 4. Execute B7 Proposed Verity AI Architecture (C4 Profile) on Canonical DEV
python -m verity.evaluation.eval_runner --config C4 --benchmark data/evaluation/benchmark_dataset.jsonl --output research/reports/eval_dev_step_10_3_B7_verity_c4.jsonl
```

---

## 10. Conclusion and Roadmap Recommendation

Phase 10.2 is successfully concluded. The comparative baseline infrastructure is fully implemented, verified, and sealed against data leakage, test set contamination, and unconstrained prompt pollution.

**Roadmap Recommendation:** Advance immediately to **Phase 10.3: Controlled Comparative Baseline Execution and Statistical Reconciliation**.

