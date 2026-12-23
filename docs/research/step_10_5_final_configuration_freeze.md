# Verity AI — Phase 10.5: Final Configuration Freeze and TEST Evaluation Readiness

**Author**: Senior Machine Learning Research Engineer and Reproducibility Auditor  
**Date**: November 26, 2026  
**Git Commit**: `52235185be18d29d3b8a7e695b819940ece29b38`  
**Working Tree Status**: Modified / Untracked (Uncommitted Phase 9–10 remediation refinements and audit scripts; all runtime and baseline scripts hashed and frozen)  
**Host Environment**: Windows 10, Python 3.10.11, scikit-learn 1.7.2, NumPy 1.26.4, FAISS 1.15.1, Ollama 0.40.17 (`qwen3:4b-instruct-2507-q4_K_M`, digest `0edcdef34593`), 12 CPU Cores, 15.68 GB RAM  
**Scope**: Final Configuration Freeze and Readiness Verification for Reserved 100-Claim TEST Benchmark  
**Core Constraint Compliance**: **Strict Zero TEST Access Maintained.** Zero TEST records read, parsed, or evaluated.

---

## 1. Executive Summary & Phase Objectives

Phase 10.5 establishes the permanent, locked experimental configuration freeze for Verity AI and all six comparative baseline systems following the successful B6 Standard Dense RAG remediation in Phase 10.4.1.

The primary objectives achieved in this phase include:
1. **Comparative DEV Evaluation Closure**: Formally accepting the Phase 10.4.1 verdict (`VERIFIED WITH DOCUMENTED LIMITATIONS — READY FOR FINAL CONFIGURATION FREEZE`), treating the remediated B6 results as authoritative, preserving defective historical B6 records exclusively as audit history, and confirming 100% bitwise invariance of all six frozen reference artifacts across all 700 evaluation records.
2. **Scientific Interpretation & Narrative Corrections**: Rigorously correcting past overclaims, establishing precise factual boundaries, retracting marketing-style assertions ("15x safer", "policy fact memorization", "catastrophic safety degradation"), and transparently presenting comparative metric trade-offs across all seven systems.
3. **Seven-System Configuration Freeze**: Freezing model hyper-parameters, vector store indices, embedding revisions, prompt templates, and feature extractors across Groups A, B, C, and D.
4. **Held-Out TEST Evaluation Protocol**: Pre-registering the locked execution plan for the reserved 100-claim TEST partition (700 evaluation records, 4 final supervised DEV fits, isolated cache namespaces, full denominator preservation, and fail-fast exception policies).
5. **Locked Statistical Analysis Protocol**: Pre-registering primary hypotheses (P1, P2) and secondary hypotheses (H3, H4) with exact two-sided McNemar tests, Newcombe Method 10 paired difference 95% confidence intervals, Benjamini-Hochberg FDR adjustments, and prospective active-class metric conventions.
6. **Deterministic Readiness Verification**: Validating the end-to-end TEST runner and supervised fitting pipeline using synthetic fixtures exclusively, guaranteeing zero TEST split contamination.

---

## 2. Closure of Comparative DEV Evaluation

### 2.1 Acceptance of Authoritative Results
The comparative DEV evaluation is formally closed under the Phase 10.4.1 verdict:
```
VERIFIED WITH DOCUMENTED LIMITATIONS — READY FOR FINAL CONFIGURATION FREEZE
```
- **Authoritative B6 Dataset**: `data/evaluation/results/eval_dev_step_10_4_1_B6_standard_rag_corrected.jsonl` (SHA-256: `f587df9162b0fed089f32f8ebd40e6b7281e325d9dc7be554fb74232a99ce8da`).
- **Defective B6 Dataset**: `data/evaluation/results/eval_dev_step_10_3_B6_standard_rag.jsonl` is permanently archived as implementation defect audit history.
- **Record Verification**: Exactly 700 evaluation records audited (100 records per system across B1, B2, B3, B4, B5, B6, B7).
- **DEV Inference Status**: Zero live inference or model retraining was performed on DEV during Phase 10.5.

### 2.2 Frozen Reference Artifact Invariance Audit
All six frozen reference artifacts were re-verified via deterministic SHA-256 hashing:

| Frozen Artifact Name | File Path | Authoritative SHA-256 Hash | Verification Status |
| :--- | :--- | :--- | :---: |
| **Canonical DEV Benchmark** | `data/evaluation/benchmark_dataset.jsonl` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | **VERIFIED** |
| **Derived Acronym Cohort B** | `data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl` | `a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb` | **VERIFIED** |
| **Historical Canonical A0** | `data/evaluation/results/eval_dev_ollama_...A0...jsonl` | `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b` | **VERIFIED** |
| **Source Registry** | `data/sources.csv` | `355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34` | **VERIFIED** |
| **FAISS Vector Index** | `data/vector_store/faiss.index` | `d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0` | **VERIFIED** |
| **Corpus Chunk Metadata** | `data/vector_store/chunks.json` | `0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd` | **VERIFIED** |

### 2.3 Deterministic Check of Reconciled DEV Metrics
A lightweight verification script (`scripts/verify_step_10_5_freeze.py`) independently reconstructed the canonical DEV metrics:
- **Ground Truth Support on DEV**: 54 `SUPPORTED`, 31 `CONTRADICTED`, 6 `PARTIALLY_SUPPORTED`, 9 `INSUFFICIENT_EVIDENCE` (Total = 100).
- **Corrected B6 Predicted Distribution**: 24 `SUPPORTED`, 32 `CONTRADICTED`, 20 `PARTIALLY_SUPPORTED`, 9 `INSUFFICIENT_EVIDENCE`, 14 `CONFLICTING_EVIDENCE`, 0 `TEMPORALLY_UNDETERMINED`.
- **Corrected B6 Confusion Matrix** (Labels: `SUP`, `CON`, `PAR`, `INS`, `CNF`, `TEM`):
  $$\begin{pmatrix} 24 & 0 & 18 & 3 & 8 & 0 \\ 0 & 28 & 1 & 2 & 0 & 0 \\ 0 & 4 & 1 & 0 & 1 & 0 \\ 0 & 0 & 0 & 4 & 5 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 \end{pmatrix}$$
- **Corrected B6 Weighted F1**: Reconstructed value is **0.652479**, confirming the reported **0.6525** value.
- **Statistical Intervals**:
  - P1 (B7 vs B5): Difference = $+24.00\text{ pp}$, exact McNemar $p = 0.0002715$, Newcombe 95% CI: $[+0.1186, +0.3504]$.
  - P2 (B7 vs B6): Difference = $+4.00\text{ pp}$, exact McNemar $p = 0.6271$, Newcombe 95% CI: $[-0.0794, +0.1576]$.
  - H3 (B6 vs B5): Difference = $+20.00\text{ pp}$, exact McNemar $p = 0.0005351$, Benjamini-Hochberg $p = 0.001070$.
  - H4 (B7 vs B4): Difference = $-1.00\text{ pp}$, exact McNemar $p = 1.0000$, Benjamini-Hochberg $p = 1.0000$.

---

## 3. Scientific Interpretation & Research Narrative Corrections

To ensure the scientific credibility of the research paper and final-year report, Phase 10.5 strictly corrects several narrative assertions made in earlier drafts:

### 3.1 Transparent Comparative Trade-offs (No Claim of Unilateral Dominance)
The evaluation shows nuanced trade-offs across different paradigms rather than unilateral dominance by any single system:
- **Highest Balanced Accuracy**: **B7 Verity AI** (**64.49%** vs B6: 48.97%, B4: 46.94%, B1: 45.09%, B3: 41.38%, B2: 39.05%, B5: 34.84%).
- **Highest Active Macro F1**: **B7 Verity AI** (**0.5371** vs B6: 0.5064, B4: 0.4755, B1: 0.4568, B3: 0.4460, B2: 0.3505, B5: 0.2261).
- **Highest Raw Accuracy**: **B4 Linear SVM** (**62.00%** vs B7: 61.00%, B3: 61.00%, B1: 58.00%, B6: 57.00%, B2: 42.00%, B5: 37.00%).
- **Highest Weighted F1**: **B6 Standard Dense RAG** (**0.6525** vs B7: 0.6228, B4: 0.5962, B3: 0.5846, B1: 0.5643, B2: 0.4295, B5: 0.2871).

**Core Scientific Finding**: Proposed Verity AI does not claim top performance on every single metric. Instead, Verity AI achieves the best trade-off between **high accuracy (61%)**, **balanced multi-class sensitivity (64.49%)**, and **rigorous safety restraint (only 2 False SUPPORTED errors)**.

### 3.2 Correction of Unsupported Interpretations
1. **Retraction of "15x Safer" Claim**:
   - *Previous narrative*: "Verity AI is 15x safer than traditional classifiers."
   - *Corrected scientific finding*: On canonical DEV, B4 produced 20 False SUPPORTED predictions (15 on CONTRADICTED claims), while B7 produced 2 False SUPPORTED predictions (1 on a CONTRADICTED claim). This represents an exact **90.00% relative reduction in total False SUPPORTED predictions** and a **93.33% relative reduction on CONTRADICTED claims**.
2. **Removal of "Catastrophic Real-World Safety Degradation"**:
   - The phrase was overly sensational. It is replaced with an objective discussion of **error distribution disparity**: traditional bag-of-words classifiers heavily skew errors toward false confirmation, which poses unacceptable risks for public benefit eligibility verification.
3. **Clarification of Traditional Baseline Mechanism**:
   - *Previous narrative*: "Traditional classifiers memorized policy facts."
   - *Corrected scientific finding*: Traditional classifiers learned **lexical n-gram co-occurrence patterns** (e.g., token associations between scheme names and verdict categories within the 80 training claims per fold) rather than semantic factual reasoning.
4. **Attribution of B7 vs B6 Performance Difference**:
   - The +4.00 pp accuracy and +15.52 pp balanced accuracy difference between B7 and B6 reflects the cumulative architectural profile (C4) combining temporal filtering, scheme isolation, and contradiction handling. Individual mechanism contributions cannot be claimed without factorial ablation on the Standard RAG backbone.
5. **Statistical Power & Hypothesis P2**:
   - We do not assert that P2 failed to achieve significance "solely due to sample size". The observed difference of +4.00 pp on DEV ($N=100$) with 38 discordant pairs yields $p = 0.6271$. Whether this difference reflects true superiority or sampling variation will be decisively evaluated on the held-out TEST set.
6. **Supervised Baseline Limitations & Information Asymmetry**:
   - Traditional models were trained in a low-resource regime (80 training instances per CV fold) without external knowledge access, whereas LLM-based systems leveraged pre-trained weights and document retrieval. This context must always accompany comparisons.

---

## 4. Frozen System Configurations

All seven comparative configurations are permanently locked in [step_10_5_frozen_system_configurations.json](file:///d:/Verity%20AI/research/reports/step_10_5_frozen_system_configurations.json).

### Group A: Traditional Supervised Baselines (B1–B4)
- **Feature Extraction**: `TfidfVectorizer(lowercase=True, strip_accents='unicode', ngram_range=(1, 2), min_df=2, max_features=500, sublinear_tf=True, norm='l2')`.
- **Fit Scope for TEST**: Fitted strictly once on all 100 canonical DEV claims. Zero TEST information (claim text, labels, or IDF statistics) may influence the feature pipeline.
- **scikit-learn Version**: `1.7.2`.
- **Estimators**:
  - **B1**: `LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', class_weight='balanced', max_iter=1000, random_state=42)`
  - **B2**: `DecisionTreeClassifier(criterion='gini', max_depth=10, min_samples_split=2, class_weight='balanced', random_state=42)`
  - **B3**: `RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced', random_state=42, n_jobs=-1)`
  - **B4**: `LinearSVC(C=1.0, loss='squared_hinge', class_weight='balanced', max_iter=2000, random_state=42)`

### Group B: Standalone Parametric LLM (B5)
- **Model**: `qwen3:4b-instruct-2507-q4_K_M` (digest: `0edcdef34593`).
- **Generation Parameters**: `temperature=0.0`, `max_output_tokens=4096`, `timeout=240.0s`, `max_retries=0`.
- **Prompt Fingerprint**: `9ccb4b8b88fb759f600f8c4e5f855e04b0bad3dda5ab488129686692d932e895`.
- **Retrieval**: Strictly disabled (zero external evidence).
- **TEST Cache Namespace**: `cache/comparative_b5_test`.

### Group C: Standard Dense RAG Baseline (B6 Corrected)
- **Model**: `qwen3:4b-instruct-2507-q4_K_M` (digest: `0edcdef34593`).
- **Retrieval Infrastructure**: Persisted FAISS index (`d0e0fa59...`) and chunks (`0015b12d...`), 1,114 chunks, 384 dimensions.
- **Embedding Model**: `intfloat/multilingual-e5-small` (upstream revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`).
- **Retrieval Parameters**: Top-3 dense retrieval, `"query: "` prefix, unconstrained cosine similarity. No temporal filtering, no scheme isolation.
- **Prompt Template SHA-256**: `ca11bd886ccd68b97c88ccd2bb3e902edae8b3048416c8b0fd21fb38f9af7e81`.
- **Fail-Fast Policy**: Raises `RuntimeError` if vector store size $\ne 1114$, dimension $\ne 384$, or retrieval returns 0 excerpts.
- **TEST Cache Namespace**: `cache/comparative_b6_test`.

### Group D: Proposed Verity AI (B7 C4 Profile)
- **Model**: `qwen3:4b-instruct-2507-q4_K_M` (digest: `0edcdef34593`).
- **Configuration Fingerprint**: `ecc66bcea2705ef7`.
- **Active Components**: A1 (Temporal retrieval filtering), A2 (Scheme boundary isolation), A3 (Phase-aware contradiction handling), A4.1 (Runtime scheme alias normalization), A4.2 (Runtime canonical metadata fallback), A4.3 (Ingestion metadata normalization), D0–D8 (Complete modular verification pipeline). Simulated metadata loss disabled.
- **TEST Cache Namespace**: `cache/comparative_b7_test`.

---

## 5. Model, Corpus & Code Provenance

Recorded in [step_10_5_reproducibility_manifest.json](file:///d:/Verity%20AI/research/reports/step_10_5_reproducibility_manifest.json):

1. **Language Model Provenance**:
   - Model Tag: `qwen3:4b-instruct-2507-q4_K_M`
   - Short Digest: `0edcdef34593`
   - Format: GGUF (`Q4_K_M` quantization)
   - Parameters: 4.0B, architecture `qwen3`
   - Temperature: 0.0, Max Tokens: 4096, Timeout: 240s, Retries: 0
2. **Embedding Model Provenance**:
   - Model: `intfloat/multilingual-e5-small`
   - Embedding Dimension: 384
   - Upstream Git Revision: `614241f622f53c4eeff9890bdc4f31cfecc418b3`
3. **Corpus & Vector Store Provenance**:
   - Indexed Chunks: 1,114 chunks
   - FAISS Index Hash: `d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0`
   - Chunk Metadata Hash: `0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd`
   - Source Registry Hash: `355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34`
4. **Script & Harness SHA-256 Hashes**:
   - `scripts/run_standard_rag_baseline.py`: `7119e34346761899a8b1113b2c15112f45ea0751bfa7d9d0426b3c07659d6be4`
   - `scripts/run_traditional_baselines.py`: `2ae7976e330be424a66a1efc5ef0c8fe4fcda8a16dbd7f0b5d8d3fef1c46366d`
   - `scripts/run_standalone_llm_baseline.py`: `e1069677338ba33501ebf010360a7e08922896593f66904db66ce0d8a57ec399`
   - `scripts/comparative_utils.py`: `9165ea933b9e4a775aa7fcb3ce8b9a117b433e506698fc5c721b026df0587d55`
   - `scripts/evaluate_step_10_4_1_reconciled.py`: `ef54d1d23ce2ebfe188e7d22f6fa3478e8784d56d817b9b1ec5b51b75a2a9bb4`
   - `scripts/run_comparative_test_evaluation.py`: `5df6fc94d13f9f91a92e10a761ec8198f399435b62e431057e937d7a46f236ba`
   - `tests/test_b6_standard_rag_remediation.py`: `97305d2146e5071197779f714dbe15fdfaa7f272c49df5d3d4b68e7ec89baee3`
   - `tests/test_comparative_baselines.py`: `d8c520db7c5417ff16ef9f1d06e23bfe4c520dcfb65b6e680a6c6c596637b120`

---

## 6. Locked Held-Out TEST Evaluation Protocol

Pre-registered in [step_10_5_test_evaluation_protocol.json](file:///d:/Verity%20AI/research/reports/step_10_5_test_evaluation_protocol.json):

1. **Target Benchmark Split**: `TEST` partition of `data/evaluation/benchmark_dataset.jsonl` (exactly 100 claims).
2. **Planned Execution Volume**:
   - Supervised Fits: Exactly 4 model fits (B1, B2, B3, B4) trained once on all 100 canonical DEV claims.
   - Predictions:
     - B1 (Logistic Regression): 100 TEST predictions
     - B2 (Decision Tree): 100 TEST predictions
     - B3 (Random Forest): 100 TEST predictions
     - B4 (Linear SVM): 100 TEST predictions
     - B5 (Standalone Qwen3): 100 TEST predictions
     - B6 (Corrected Standard RAG): 100 TEST predictions
     - B7 (Proposed Verity AI): 100 TEST predictions
   - **Total Planned TEST Records**: Exactly 700 evaluation records.
3. **Execution Denominator & Failure Policy**:
   - The full denominator ($N=100$ per system) is strictly enforced.
   - Silent dropping or omission of difficult/failed cases is prohibited.
   - Any LLM timeout, API error, or parse failure must be recorded with `predicted_verdict: "EXECUTION_ERROR"` and counted against accuracy.
4. **Cache Isolation Policy**:
   - Strict namespace isolation (`cache/comparative_b5_test/`, `cache/comparative_b6_test/`, `cache/comparative_b7_test/`).
   - Re-use or substitution of DEV cached responses is strictly prohibited.
5. **Exact Future Execution Command**:
   ```bash
   python scripts/run_comparative_test_evaluation.py --execute
   ```

---

## 7. Locked Statistical Analysis Plan

Pre-registered in [step_10_5_statistical_analysis_plan.json](file:///d:/Verity%20AI/research/reports/step_10_5_statistical_analysis_plan.json):

### 7.1 Primary Hypotheses (Nominal $\alpha = 0.05$)
1. **Primary Hypothesis P1: B7 (Verity AI) vs B5 (Standalone Qwen3)**
   - Test: Exact two-sided paired McNemar test.
   - Confidence Interval: Newcombe Method 10 paired difference 95% CI.
   - Target Effect: $\Delta = p_{\text{B7}} - p_{\text{B5}} > 0$.
2. **Primary Hypothesis P2: B7 (Verity AI) vs B6 (Corrected Standard Dense RAG)**
   - Test: Exact two-sided paired McNemar test.
   - Confidence Interval: Newcombe Method 10 paired difference 95% CI.
   - Target Effect: $\Delta = p_{\text{B7}} - p_{\text{B6}} > 0$.
   - Multiplicity: Evaluated at nominal $\alpha = 0.05$. P2 is the designated primary confirmatory test on TEST.

### 7.2 Secondary Hypotheses (Benjamini-Hochberg FDR Control at $q = 0.05$)
1. **Secondary Hypothesis H3: B6 (Corrected Standard Dense RAG) vs B5 (Standalone Qwen3)**
   - Evaluates factual grounding benefit of standard dense retrieval.
2. **Secondary Hypothesis H4: B7 (Verity AI) vs Best Traditional (B4 Linear SVM)**
   - Evaluates structured verification against fixed DEV-trained traditional SVM.
   - Multiplicity: Corrected via Benjamini-Hochberg procedure; Holm-Bonferroni FWER reported as supplementary.

### 7.3 Prospective Active-Class Definition
To prevent metric collapse or undefined behavior if the TEST partition contains a different class distribution from DEV (e.g., if `CONFLICTING_EVIDENCE` or `TEMPORALLY_UNDETERMINED` claims have non-zero support):
$$\mathcal{C}_{\text{active}} = \{c \in \text{LABEL\_ORDER} : \text{Support}_{\text{TEST}}(c) > 0\}$$
- **Balanced Accuracy** $\equiv$ **Active Macro Recall**: Unweighted mean of recalls across $\mathcal{C}_{\text{active}}$.
- **Active Macro F1**: Unweighted mean of F1 scores across $\mathcal{C}_{\text{active}}$.
- **Fixed Six-Class Macro F1**: Unweighted mean across all 6 classes (assigning 0.0 to classes with zero support).

---

## 8. Deterministic Readiness Validation

Readiness was verified through automated checks recorded in [step_10_5_readiness_validation.json](file:///d:/Verity%20AI/research/reports/step_10_5_readiness_validation.json):

1. **Unit & Regression Test Verification**:
   - `tests/test_b6_standard_rag_remediation.py`: 5 passed, 0 failed.
   - `tests/test_comparative_baselines.py`: 24 passed, 0 failed.
   - **Total unit tests passed**: **29 passed, 0 failed** in 53.47 seconds.
2. **Synthetic Pipeline Validation**:
   - Executed `scripts/run_comparative_test_evaluation.py --validate-synthetic`.
   - Verified that all 4 traditional classifiers fit cleanly on synthetic DEV fixtures and generate 100 predictions on synthetic TEST fixtures without feature leakage.
   - Verified prospective metric calculation with dynamic active-class support.
   - Verified that fallback parsing properly catches malformed responses and flags `PARSE_ERROR`.
3. **Zero TEST Access Verification**:
   - Verified that zero claims from `split == "TEST"` were loaded, inspected, or transformed.
   - Only synthetic data structures were used during readiness validation.

---

## 9. Phase 10.5 Final Verdict & Recommendations

### Final Forensic Verdict
```
====================================================================================================
FINAL VERDICT: CONFIGURATION FROZEN WITH DOCUMENTED LIMITATIONS — READY FOR FINAL TEST EVALUATION
====================================================================================================
```

### Remaining Documented Limitations
1. **Low-Resource Supervised Regime**:
   Traditional classifiers (B1–B4) are fitted on 100 canonical DEV claims. In held-out TEST evaluation, they will face out-of-domain vocabulary and syntactic distributions without ongoing adaptation.
2. **Primary Hypothesis P2 Power**:
   P2 demonstrated a +4.00 pp advantage on DEV ($p = 0.6271$). Held-out TEST evaluation ($N=100$) will serve as the independent confirmatory benchmark.
3. **Working Tree Cleanliness**:
   The working tree contains uncommitted Phase 9–10 remediation refinements and extensive audit artifacts. To ensure exact reproducibility, all script and artifact SHA-256 hashes are recorded in the reproducibility manifest.

### Recommended Next Step
- **Proceed to Phase 10.6: Final Held-Out TEST Evaluation and Research Results Closure**.
- **Execution Constraints for Phase 10.6**:
  - Execute the locked evaluation command: `python scripts/run_comparative_test_evaluation.py --execute`.
  - Perform 4 DEV model fits and generate 700 total TEST records across B1–B7.
  - Compute final comparative metrics, statistical hypothesis tests (P1, P2, H3, H4), and final publication figures.
  - Do NOT execute Phase 10.6 until authorized.
  - **STOP.**

