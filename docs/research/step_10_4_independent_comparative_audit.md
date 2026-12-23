# Verity AI — Phase 10.4: Independent Comparative Result Audit, Baseline Integrity Verification and Research Closure Report

**Author**: Independent Senior Machine Learning Research Auditor, RAG Evaluation Specialist, and Statistical Reproducibility Reviewer  
**Date**: November 25, 2026  
**Git Commit**: `52235185be18d29d3b8a7e695b819940ece29b38`  
**Host Environment**: Windows 10, Python 3.10.11, scikit-learn 1.7.2, NumPy 1.26.4, FAISS 1.15.1, Ollama 0.40.17 (`qwen3:4b-instruct-2507-q4_K_M`, digest `0edcdef34593`), 12 CPU Cores, 15.68 GB RAM  
**Audit Scope**: Phase 10.3 Seven-System Comparative DEV Evaluation (700 Raw Evaluation Records across B1–B7). **Strict Zero TEST Access Maintained.**  

---

## 1. Final Audit Verdict & Executive Summary

### Final Audit Verdict
```
NOT VERIFIED — MATERIAL BASELINE INTEGRITY ISSUE
```

### Executive Summary
An independent forensic audit of the Phase 10.3 seven-system comparative evaluation was conducted across all 700 raw evaluation records, execution manifests, model configurations, and mathematical metrics.

The audit verified that:
1. **Raw Record & Artifact Integrity**: Exactly 100 evaluation records were generated for each of the seven systems (700 total), matching the canonical DEV benchmark cases with zero duplicates, zero missing cases, 100% gold label fidelity, zero execution errors, zero timeouts, and **zero TEST record access**.
2. **Frozen Reference Artifacts**: All six frozen reference artifacts (canonical DEV benchmark, derived acronym cohort B, historical canonical A0, source registry, FAISS index, and chunk metadata) remain **100% bitwise invariant** pre- and post-audit.
3. **Traditional ML (Group A) Provenance**: All 20 cross-validation fits (5 folds $\times$ 4 models) across B1–B4 strictly adhered to the approved fold manifest, with disjoint train/val splits and training-only TF-IDF feature fitting.
4. **Standalone Qwen3 (B5) & Proposed Verity AI (B7)**: B5 executed with zero external retrieval. B7 executed the complete canonical C4 architecture (D0–D8) and demonstrated **100/100 case agreement (100.0%)** with historical canonical A0.

**CRITICAL AUDIT FINDING — FATAL B6 BASELINE DEFECT**:  
A forensic investigation into the reported 9.0% accuracy and 96 `INSUFFICIENT_EVIDENCE` collapse of **B6 Standard Dense RAG** revealed a critical implementation defect:
- In `scripts/run_standard_rag_baseline.py` (line 270), `get_vector_store()` instantiated a new, uninitialized `VectorStore` instance with `self.size = 0`.
- The persisted FAISS index and chunk metadata in `data/vector_store` were **never loaded** (`VectorStore.load()` was never called).
- As a consequence, `vector_store.search()` returned an empty list (`[]`) for **100 out of 100 evaluated claims**.
- The prompt formatter inserted `"[No evidence excerpts retrieved]"` into every single LLM prompt.
- Local Qwen3-4B responded logically to the empty evidence block by abstaining with `INSUFFICIENT_EVIDENCE` (96 claims) or `CONFLICTING_EVIDENCE` (4 claims).
- **B6 never executed retrieval-augmented generation.**
- The Phase 10.3 narrative attributing this collapse to "Standard RAG Context Fragmentation" and "retrieval noise" was factually incorrect and predicated on an uninitialized retrieval baseline.
- Consequently, primary hypothesis **P2 (B7 vs B6)** and secondary hypothesis **H3 (B6 vs B5)** are **scientifically compromised and invalid**.

In strict adherence to the Phase 10.4 governance protocol (*"If a material defect is identified, report it and stop comparative closure. Do not silently fix or rerun B6."*), the comparative evaluation phase cannot be certified. The final verdict is **NOT VERIFIED — MATERIAL BASELINE INTEGRITY ISSUE**.

---

### Research-Ready Comparative Performance Table (Canonical DEV, $N=100$)

| System ID | Baseline System Name | Group | Accuracy | Balanced Accuracy | Active Macro Precision | Active Macro Recall | Active Macro F1 | Fixed 6-Class Macro F1 | Weighted F1 | False SUPPORTED | False SUP on CON | Integrity Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** | TF-IDF + Logistic Regression | A | 58.00% | 45.09% | 0.3504 | 0.3006 | 0.4568 | 0.3045 | 0.5643 | 19 | 15 | **VERIFIED** |
| **B2** | TF-IDF + Decision Tree | A | 42.00% | 39.05% | 0.2375 | 0.2604 | 0.3505 | 0.2337 | 0.4295 | 10 | 7 | **VERIFIED** |
| **B3** | TF-IDF + Random Forest | A | 61.00% | 41.38% | 0.4309 | 0.2759 | 0.4460 | 0.2973 | 0.5846 | 24 | 16 | **VERIFIED** |
| **B4** | TF-IDF + Linear SVM | A | **62.00%** | 46.94% | 0.3646 | 0.3129 | 0.4755 | 0.3170 | 0.5962 | 20 | 15 | **VERIFIED** |
| **B5** | Standalone Qwen3-4B | B | 37.00% | 34.84% | 0.2535 | 0.2323 | 0.2261 | 0.1508 | 0.2871 | 0 | 0 | **VERIFIED** |
| **B6** | Standard Dense RAG | C | *9.00%* | *25.00%* | *0.0156* | *0.1667* | *0.0429* | *0.0286* | *0.0154* | *0* | *0* | **DEFECT (EMPTY RETRIEVAL)** |
| **B7** | **Proposed Verity AI (C4 Profile)** | **D** | **61.00%** | **64.49%** | **0.3594** | **0.4299** | **0.5371** | **0.3580** | **0.6228** | **2** | **1** | **VERIFIED** |

*Averaging convention: Active Macro Precision, Recall, and F1 represent the unweighted average across the four represented classes on DEV (`SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`). Fixed Six-Class Macro F1 assigns 0.0 F1 to unrepresented classes (`CONFLICTING_EVIDENCE`, `TEMPORALLY_UNDETERMINED`).*

---

## 2. Forensic Audit of B6 Standard Dense RAG

### 2.1 The Observed Anomaly
Phase 10.3 reported that B6 achieved an accuracy of only 9.0%, with **96 out of 100 claims classified as `INSUFFICIENT_EVIDENCE`** and 4 claims classified as `CONFLICTING_EVIDENCE`. Zero claims were predicted as `SUPPORTED` or `CONTRADICTED`. The execution report attributed this finding to:
> *"Standard RAG Context Fragmentation Effect: Unfiltered top-3 dense retrieval retrieves disjointed fragments across schemes... a calibrated LLM conservatively defaults to INSUFFICIENT_EVIDENCE."*

### 2.2 Forensic Code & Execution Inspection
An inspection of `scripts/run_standard_rag_baseline.py` and the raw result file `data/evaluation/results/eval_dev_step_10_3_B6_standard_rag.jsonl` revealed the true mechanism:

1. **Uninitialized Vector Store**:
   In `scripts/run_standard_rag_baseline.py` (lines 263–270):
   ```python
   from verity.ingestion.embedder import get_embedding_model
   from verity.retrieval.vector_store import get_vector_store

   vector_store = get_vector_store()
   embedder = get_embedding_model()
   ```
   In `verity/retrieval/vector_store.py` (lines 452–455):
   ```python
   def get_vector_store() -> VectorStore:
       """Return a VectorStore instance configured from runtime settings."""
       from verity.config import get_settings
       cfg = get_settings().vector_store
       return VectorStore(dimension=cfg.embedding_dimension)
   ```
   `get_vector_store()` constructs an empty in-memory `VectorStore` with an unpopulated FAISS index (`IndexFlatIP(384)`) and `self.size = 0`. To load the persisted corpus, `vector_store.load(directory)` or `VectorStore.from_persisted(directory)` must be called. In `run_standard_rag_baseline.py`, neither was ever called.

2. **Silent Early Return of Empty Results**:
   In `verity/retrieval/vector_store.py` (lines 404–405):
   ```python
   if self.size == 0:
       return []
   ```
   When `evaluate_single_claim_rag()` invoked `vector_store.search(query_vector, top_k=3)`, the method silently returned `[]` (an empty list) for every claim.

3. **Prompt Formatter Injected Empty Fallback Notice**:
   In `scripts/run_standard_rag_baseline.py` (lines 67–70):
   ```python
   def format_retrieved_excerpts(results: List[VectorSearchResult]) -> str:
       if not results:
           return "[No evidence excerpts retrieved]"
   ```
   Consequently, every prompt sent to Qwen3-4B contained:
   ```
   You are an AI assistant verifying claims about Indian Government Welfare Schemes.
   Read the retrieved document excerpts below and determine whether the claim is supported.

   [No evidence excerpts retrieved]

   Claim: <claim text>
   Scheme: <scheme>
   Reference Date: <reference date>
   ```

4. **Raw Record Verification**:
   Inspection of all 100 records in `eval_dev_step_10_3_B6_standard_rag.jsonl` confirmed:
   - `retrieved_evidence_ids`: `[]` in **100/100 records (100.0%)**.
   - `retrieval_scores`: `[]` in **100/100 records (100.0%)**.
   - Raw responses: The LLM explicitly rationalized its decision based on missing evidence, e.g.:
     > *"However, no evidence excerpts were retrieved to verify this specific detail... Without explicit documentation or official scheme guidelines... it is not possible to determine whether the claim is supported... Therefore, the verdict is INSUFFICIENT_EVIDENCE."*

### 2.3 Verdict on B6 Root Cause
Following the four prespecified diagnostic options:
- **A. Genuine behavior of the approved standard RAG configuration?** **NO.**
- **B. A baseline implementation defect?** **YES — CONFIRMED.**
- **C. A prompt or evidence presentation defect?** Secondary symptom of the uninitialized store.
- **D. Insufficiently explained by available records?** NO, fully explained and mathematically reproducible.

**Audit Mandate**: Comparative closure is halted. B6 results cannot be cited in research as representing standard dense RAG.

---

## 3. Traditional Supervised ML Audit (Group A: B1–B4)

### 3.1 Training Provenance & Disjointness
The audit inspected `scripts/run_traditional_baselines.py`, `research/reports/step_10_1_dev_fold_manifest.json`, and all 400 Group A records:
1. **Fit Count**: Exactly 20 supervised model fits were performed (4 classifiers $\times$ 5 folds). **Zero fits on the full DEV benchmark occurred**, confirming that full-sample training leakage was prevented.
2. **Out-of-Fold Structure**: Each of the 100 canonical DEV claims has exactly one out-of-fold prediction per classifier.
3. **Disjointness**: Within every fold, `train_case_ids` ($N=80$) and `val_case_ids` ($N=20$) have **zero intersection** ($\text{Overlap} = 0$).
4. **Feature Isolation**: Models were trained strictly on `claim_text`. No gold labels, case IDs, metadata, or evaluation-only fields were supplied as input. TF-IDF vectorizers were fitted strictly on the 80 training samples per fold.
5. **No Hyperparameter Tuning**: Estimators adhered strictly to the frozen Phase 10.1 hyperparameters (`random_state=42`).

### 3.2 Policy-Family & Source Overlap Leakage Assessment
While case IDs were strictly disjoint, an audit of the semantic properties across folds revealed significant in-domain exposure:
- **Scheme Overlap**: Because folds were stratified by target class (`expected_category`) rather than grouped by scheme, **all 5 schemes were present in both training and validation sets in every fold (5/5 overlap across all 5 folds)**.
- **Document Source Overlap**: Gold document sources (`gold_source_ids`) had near-total overlap between training and validation:
  - Fold 0: 7/7 validation sources present in training (100%)
  - Fold 1: 6/7 validation sources present in training (85.7%)
  - Fold 2: 6/6 validation sources present in training (100%)
  - Fold 3: 7/8 validation sources present in training (87.5%)
  - Fold 4: 6/6 validation sources present in training (100%)
- **Implication**: Traditional models (B1, B3, B4) achieve their unweighted accuracy (58%–62%) largely by learning lexical associations with specific scheme names and keywords (e.g. "PM-KISAN", "Aadhaar", "carpet area", "installment"). This is an in-domain lexical memorization effect that will not generalize to novel schemes.

### 3.3 Low-Resource Supervised Constraint
- Each training fold contains only **80 claims**.
- Two verdict classes (`CONFLICTING_EVIDENCE`, `TEMPORALLY_UNDETERMINED`) have **zero gold training examples** in DEV.
- Supervised models were structurally incapable of predicting these classes.

---

## 4. Standalone LLM (B5) & Proposed Verity AI (B7) Verification

### 4.1 B5 Standalone Qwen3-4B
- **Information Isolation**: Verified that B5 received strictly `claim_text`, canonical `scheme`, and `reference_date`. `retrieved_evidence_ids` was empty (`[]`) across all 100 records.
- **Model Identity**: Verified local Ollama runner executing `qwen3:4b-instruct-2507-q4_K_M` (digest `0edcdef34593`).
- **Behavior**: Exhibits strong parametric skepticism / negation bias (CONTRADICTED recall = 96.77%, SUPPORTED recall = 9.26%), resulting in low balanced accuracy (34.84%).

### 4.2 B7 Proposed Verity AI (C4 Profile)
- **Pipeline Execution**: Verified that `verity/evaluation/eval_runner.py` invoked the complete canonical D0–D8 pipeline.
- **Historical Parity**: Fresh B7 predictions were compared against historical canonical A0 (`eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`):
  - **Verdict Agreement**: **100/100 cases (100.0%)**.
  - **Selected Evidence Agreement**: **100/100 cases (100.0%)**.
  - Confirms zero drift from the historical reference baseline.

---

## 5. Independent Metric Reconstruction & Scikit-Learn Cross-Check

All metrics were recomputed independently directly from the raw records using custom matrix arithmetic and verified against scikit-learn (`accuracy_score`, `balanced_accuracy_score`, `confusion_matrix`, `precision_recall_fscore_support`):

```
========================================================================================================
                               CONFUSION MATRICES ACROSS ALL SEVEN SYSTEMS
========================================================================================================

    B1: Logistic Regression               B2: Decision Tree                 B3: Random Forest
       SUP CON PAR INS CNF TEM               SUP CON PAR INS CNF TEM           SUP CON PAR INS CNF TEM
  SUP [ 40  14   0   0   0   0 ]        SUP [ 20  26   2   6   0   0 ]    SUP [ 44   8   0   2   0   0 ]
  CON [ 15  14   2   0   0   0 ]        CON [  7  18   2   4   0   0 ]    CON [ 16  14   0   1   0   0 ]
  PAR [  0   2   3   1   0   0 ]        PAR [  1   1   3   1   0   0 ]    PAR [  3   2   1   0   0   0 ]
  INS [  4   3   1   1   0   0 ]        INS [  2   3   3   1   0   0 ]    INS [  5   2   0   2   0   0 ]
  CNF [  0   0   0   0   0   0 ]        CNF [  0   0   0   0   0   0 ]    CNF [  0   0   0   0   0   0 ]
  TEM [  0   0   0   0   0   0 ]        TEM [  0   0   0   0   0   0 ]    TEM [  0   0   0   0   0   0 ]

    B4: Linear SVM                       B5: Standalone Qwen3-4B            B6: Standard Dense RAG (DEFECTIVE)
       SUP CON PAR INS CNF TEM               SUP CON PAR INS CNF TEM           SUP CON PAR INS CNF TEM
  SUP [ 44  10   0   0   0   0 ]        SUP [  5  25  22   0   2   0 ]    SUP [  0   0   0  53   1   0 ]
  CON [ 15  14   2   0   0   0 ]        CON [  0  30   1   0   0   0 ]    CON [  0   0   0  28   3   0 ]
  PAR [  1   1   3   1   0   0 ]        PAR [  0   4   2   0   0   0 ]    PAR [  0   0   0   6   0   0 ]
  INS [  4   3   1   1   0   0 ]        INS [  0   9   0   0   0   0 ]    INS [  0   0   0   9   0   0 ]
  CNF [  0   0   0   0   0   0 ]        CNF [  0   0   0   0   0   0 ]    CNF [  0   0   0   0   0   0 ]
  TEM [  0   0   0   0   0   0 ]        TEM [  0   0   0   0   0   0 ]    TEM [  0   0   0   0   0   0 ]

    B7: Proposed Verity AI (C4 Profile)
       SUP CON PAR INS CNF TEM
  SUP [ 25  11   8  10   0   0 ]
  CON [  1  26   2   2   0   0 ]
  PAR [  1   1   3   1   0   0 ]
  INS [  0   2   0   7   0   0 ]
  CNF [  0   0   0   0   0   0 ]
  TEM [  0   0   0   0   0   0 ]
========================================================================================================
```

All reconstructed metrics match the Phase 10.3 reported numerical metrics exactly. Zero calculation errors were detected in the raw classification metrics.

---

## 6. Statistical Hypothesis Testing & Reconciliation

Contingency tables, exact two-sided McNemar tests, Newcombe paired 95% confidence intervals, and Benjamini-Hochberg FDR adjustments were independently computed:

| Hypothesis | Comparison | Accuracy Diff ($\Delta$) | Contingency ($n_{11}, n_{00}, n_{10}, n_{01}$) | Exact McNemar $p$ | Newcombe Paired 95% CI | BH Adjusted $p$ | Audit Reconciliation Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **P1 (Primary)** | B7 vs B5 | **+24.00 pp** | (28, 30, 33, 9) | $\mathbf{0.0002715}$ | **[+11.86 pp, +35.04 pp]** | N/A (Nominal) | **VALID — REJECT H0 ($p < 0.001$)** |
| **P2 (Primary)** | B7 vs B6 | *+52.00 pp* | (7, 37, 54, 2) | *$4.4326 \times 10^{-14}$* | *[+40.47 pp, +61.49 pp]* | N/A (Nominal) | **COMPROMISED BY B6 RETRIEVAL DEFECT** |
| **H3 (Secondary)**| B6 vs B5 | *-28.00 pp* | (0, 54, 9, 37) | *$4.0560 \times 10^{-5}$* | *[-39.53 pp, -15.32 pp]*| *$8.1121 \times 10^{-5}$* | **COMPROMISED BY B6 RETRIEVAL DEFECT** |
| **H4 (Secondary)**| B7 vs B4 | **-1.00 pp** | (29, 6, 32, 33) | **1.0000** | **[-14.56 pp, +16.50 pp]** | **1.0000** | **VALID (EXPLORATORY) — FAIL TO REJECT H0** |

### Statistical Audit Findings:
1. **P1 (B7 vs B5)**: Confirmed valid. Verity AI demonstrates statistically significant superiority over standalone Qwen3-4B ($p < 0.001$), with a Newcombe 95% CI showing a minimum population advantage of +11.86 pp.
2. **P2 (B7 vs B6) and H3 (B6 vs B5)**: While mathematically reproducible from the raw records, these tests compare against an uninitialized retrieval baseline that received no evidence. **They cannot be cited as valid architectural comparisons.**
3. **H4 (B7 vs B4)**: Confirmed not statistically significant ($p = 1.0000$). B7 and B4 have virtually identical unweighted accuracy (61% vs 62%). However, H4 is an exploratory pooled OOF comparison, and a failure to reject $H_0$ does not imply statistical equivalence.
4. **FWER Note**: Nominal primary tests at $\alpha=0.05$ do not control family-wise error rate across multiple endpoints.

---

## 7. Safety & Public Administration Risk Audit

### 7.1 Reconstructed False SUPPORTED Errors
- **B4 (Linear SVM)**: **20 False SUPPORTED predictions**, of which **15 were factually CONTRADICTED claims**.
- **B7 (Verity AI)**: **2 False SUPPORTED predictions**, of which **1 was a factually CONTRADICTED claim**.

### 7.2 Correction of Reporting Errors
1. **Mathematical Correction**:
   - Total False SUPPORTED reduction:
     $$\frac{20 - 2}{20} = \mathbf{90.00\%} \quad (\text{Phase 10.3 incorrectly claimed } 95\%)$$
   - False SUPPORTED on CONTRADICTED reduction:
     $$\frac{15 - 1}{15} = \mathbf{93.33\%}$$
2. **Narrative Retraction**:
   - The Phase 10.3 claim of a *"95% reduction in public administration risk"* is **unsupported and hereby retracted**.
   - These figures represent observed benchmark false-positive error reductions on DEV, not actuarial estimates of real-world public administration risk.
3. **Abstention vs Safety**:
   - Standalone Qwen3 (B5) and Standard RAG (B6) had zero false SUPPORTED predictions.
   - However, B5 achieved this only because it recalled just 9.26% of supported claims (extreme skepticism), and B6 achieved this because it collapsed to 96% `INSUFFICIENT_EVIDENCE` due to empty retrieval.
   - **A model that rarely verifies claims is non-functional, not safe.**

---

## 8. Discrepancy Ledger Summary

The complete discrepancy ledger has been recorded in `research/reports/step_10_4_discrepancy_ledger.csv`:

| Issue ID | System | Category | Severity | Description & Finding |
| :--- | :---: | :---: | :---: | :--- |
| **DISC-001** | B6 | Baseline Defect | **CRITICAL** | `scripts/run_standard_rag_baseline.py` failed to load persisted `VectorStore`. 100/100 claims received empty retrieval. |
| **DISC-002** | B6 / B7 | Statistical Invalidation | **CRITICAL** | P2 (B7 vs B6) and H3 (B6 vs B5) are invalidated as architectural comparisons. |
| **DISC-003** | B7 vs B4 | Narrative Error | **MODERATE** | Erroneous claim of "95% reduction in public administration risk". Authoritative figure is 90.00% reduction in benchmark false SUPPORTED errors. |
| **DISC-004** | B5 / B6 | Safety Misconception | **LOW** | B5/B6 zero false SUPPORTED errors reflect collapse and abstention, not genuine safety. |

---

## 9. Frozen Reference Artifact Verification

All six frozen reference artifacts were verified pre-audit and post-audit with 100% bitwise matching:

- **Canonical DEV Benchmark**: `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` — **VERIFIED**
- **Derived Acronym Cohort B**: `a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb` — **VERIFIED**
- **Historical Canonical A0**: `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b` — **VERIFIED**
- **Source Registry**: `355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34` — **VERIFIED**
- **FAISS Vector Index**: `d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0` — **VERIFIED**
- **Corpus Chunk Metadata**: `0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd` — **VERIFIED**

---

## 10. Remediation Requirements & Next Steps

### Mandatory Remediation for Phase 10.4.1
To restore scientific credibility and achieve valid comparative closure:
1. **Remediate B6 Runner**:
   In `scripts/run_standard_rag_baseline.py`, replace:
   ```python
   vector_store = get_vector_store()
   ```
   with:
   ```python
   vector_store = VectorStore.from_persisted(DEFAULT_VECTOR_STORE_DIR)
   ```
2. **Re-Execute B6 Standard RAG (Controlled 100-Case Evaluation)**:
   Run B6 on canonical DEV to generate genuine top-3 retrieved excerpts and realistic RAG predictions.
3. **Reconcile P2 and H3**:
   Recompute P2 (B7 vs B6) and H3 (B6 vs B5) using genuine B6 evaluation records.
4. **Independent Re-Audit**:
   Verify remediated results in Phase 10.4.1 before proceeding to configuration freeze.

**Strict Prohibition**: Progress to TEST evaluation remains strictly prohibited until Phase 10.4.1 remediation and independent verification are complete.

