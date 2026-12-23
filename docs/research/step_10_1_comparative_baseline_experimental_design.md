# Phase 10.1: Comparative Machine Learning and LLM Baseline Architecture Audit and Experimental Design

**Document Type:** Research Architecture Audit & Experimental Evaluation Protocol  
**Date:** 2026-11-25  
**Author Role:** Senior Machine Learning Research Engineer, NLP Classification Specialist, RAG Architecture Engineer, Statistical Evaluation Specialist, and Independent Reproducibility Auditor  
**Git Commit:** `52235185be18d29d3b8a7e695b819940ece29b38`  
**Execution Environment:** Local Windows Workspace (`d:\Verity AI`), Scikit-Learn `1.7.2`, Ollama Local Inference (`qwen3:4b-instruct-2507-q4_K_M`, 2.5 GB), FAISS Dense Retrieval (`intfloat/multilingual-e5-small`, 384 dim, 1,114 chunks)  
**Inference Status:** **ZERO INFERENCE CALLS & ZERO MODEL TRAINING** (Deterministic architectural design, split generation, and feature protocol definition)  

---

## 1. Executive Summary and Readiness Verdicts

With the formal closure of the Phase 9 architectural ablation program, this document establishes the experimental design, evaluation protocols, and technical baselines for **Phase 10: Comparative Baseline Evaluation**.

The objective of Phase 10 is to evaluate whether and by how much the proposed Verity AI evidence-aware verification architecture outperforms:
1. **Standalone Parametric LLMs** (without external retrieval).
2. **Standard Dense RAG** (conventional dense retrieval without verification mechanisms).
3. **Traditional Supervised Machine Learning Classifiers** (text-only feature extraction).

### 1.1 Formal Readiness Verdicts

| Category | Verdict | Key Scientific Justification |
| :--- | :--- | :--- |
| **A. Ablation Phase Closure** | **CLOSED AND FROZEN** | All ablations (A0–A4.3) reconciled directly from raw evaluation files; 150/150 ingestion tests passed. |
| **B. Traditional Supervised Baselines** | **APPROVED WITH DOCUMENTED LIMITATIONS** | 5-fold Stratified CV on DEV approved; limited to 4 active classes; no independent training split available. |
| **C. Standalone LLM Baseline** | **APPROVED FOR IMPLEMENTATION** | Zero-shot Ollama Qwen3-4B with neutral prompt; tests parametric memory without external evidence. |
| **D. Standard RAG Baseline** | **APPROVED FOR IMPLEMENTATION** | Dense FAISS top-3 + Qwen3-4B; isolates the causal contribution of Verity AI's verification pipeline. |
| **E. Comparative Evaluation Readiness** | **READY FOR CONTROLLED BASELINE IMPLEMENTATION** | All feature configurations, fold assignments, prompts, and statistical plans frozen. |

### 1.2 System-Specific Approval Statuses

| Candidate Baseline System | Architecture Category | Assigned ID | Implementation Approval Status |
| :--- | :--- | :--- | :--- |
| **TF-IDF + Logistic Regression** | Traditional ML (Claim-Only) | **B1** | **APPROVED WITH DOCUMENTED LIMITATIONS** |
| **TF-IDF + Decision Tree** | Traditional ML (Claim-Only) | **B2** | **APPROVED WITH DOCUMENTED LIMITATIONS** |
| **TF-IDF + Random Forest** | Traditional ML (Claim-Only) | **B3** | **APPROVED WITH DOCUMENTED LIMITATIONS** |
| **TF-IDF + Linear Support Vector Machine** | Traditional ML (Claim-Only) | **B4** | **APPROVED WITH DOCUMENTED LIMITATIONS** |
| **Standalone Qwen3-4B (Zero-Shot)** | Standalone LLM (No Evidence) | **B5** | **APPROVED FOR IMPLEMENTATION** |
| **Standard RAG (Dense FAISS Top-3 + LLM)** | Standard RAG (Unfiltered Evidence) | **B6** | **APPROVED FOR IMPLEMENTATION** |
| **Proposed Verity AI (Full C4 Architecture)**| Evidence-Aware Verification | **B7** | **APPROVED FOR IMPLEMENTATION (Fresh Run)** |

---

## 2. Comparative Research Objectives

To prevent conceptual conflation, this experimental design explicitly formalizes two distinct research questions:

$$\mathbf{RQ\text{-}C1:\ Architecture\ Grounding\ Question}$$
$$\textit{How does the proposed Verity AI architecture compare with standalone LLM and standard RAG approaches using the same underlying language model?}$$
- **Scientific Focus:** Isolates the causal impact of Verity AI's multi-stage verification pipeline (temporal filtering A1, scheme isolation A2, phase contradiction A3, alias normalization A4.1, metadata fallback A4.2, and D0–D8 decision rules) against standard dense RAG and pure parametric memory, holding the base model (Qwen3-4B), prompt formatting, and corpus constant.

$$\mathbf{RQ\text{-}C2:\ Predictive\ Paradigm\ Question}$$
$$\textit{How do traditional supervised text classification models perform on the welfare policy claim classification task compared with evidence-grounded verification approaches?}$$
- **Scientific Focus:** Evaluates the extent to which welfare policy claims can be classified purely from lexical claim surface features (e.g. phrasing, monetary figures, keywords) without external knowledge, versus requiring retrieval-grounded verification.
- **Fundamental Task Distinction:**  
  $$\text{Claim-Only Classification } (y = f(\text{claim})) \quad \mathbf{\ne} \quad \text{Evidence-Grounded Verification } (y = f(\text{claim}, \text{evidence}, \text{dates}, \text{rules}))$$
  Traditional models predict truth labels from surface text statistics. Verity AI and RAG evaluate claims against official policy documents. These tasks must never be presented as identical.

---

## 3. Dataset Inventory, Feasibility Analysis, and Leakage Prevention

### 3.1 Benchmark Dataset Structure
Forensic inspection of `data/evaluation/benchmark_dataset.jsonl` establishes:
- **Total Records in File:** Exactly 200 records.
- **Canonical DEV Split:** Exactly **100 claims** (`split == "DEV"`).
- **Reserved TEST Split:** Exactly **100 claims** (`split == "TEST"`).
- **Independent TRAIN Split:** **0 claims available** (No separate training split exists in the repository).

$$\mathbf{Strict\ TEST\ Protection\ Rule:}\ \text{TEST split claims were counted strictly via metadata tags. Zero TEST claims}$$
$$\text{or labels were read, parsed, inspected, or transformed. TEST remains 100\% unaccessed and frozen.}$$

### 3.2 Canonical DEV Split Class and Scheme Distribution
- **Gold Label Distribution (100 DEV claims):**
  - `SUPPORTED`: **54** ($54.0\%$)
  - `CONTRADICTED`: **31** ($31.0\%$)
  - `INSUFFICIENT_EVIDENCE`: **9** ($9.0\%$)
  - `PARTIALLY_SUPPORTED`: **6** ($6.0\%$)
  - `CONFLICTING_EVIDENCE`: **0** ($0.0\%$)
  - `TEMPORALLY_UNDETERMINED`: **0** ($0.0\%$)
- **Scheme Distribution (100 DEV claims):**
  - Exactly 20 claims per scheme across all 5 schemes:
    - `PM-KISAN`: 20 claims (10 Supp, 6 Cont, 2 Part, 2 Insuf)
    - `Ayushman Bharat PM-JAY`: 20 claims (10 Supp, 7 Cont, 1 Part, 2 Insuf)
    - `PM Awas Yojana Urban`: 20 claims (12 Supp, 5 Cont, 1 Part, 2 Insuf)
    - `PM Ujjwala Yojana`: 20 claims (12 Supp, 5 Cont, 1 Part, 2 Insuf)
    - `National Scholarship Portal - CSSS`: 20 claims (10 Supp, 8 Cont, 1 Part, 1 Insuf)

### 3.3 Leakage Risk Assessment
A deterministic text-matching and similarity analysis across all 100 DEV claims revealed:
- **Exact Duplicate Claims:** **0** (100 unique claim texts).
- **Near-Duplicate Pairs:** Pairwise word-level Jaccard similarity across all 4,950 pairs identified **0 pairs with Jaccard similarity $\ge 0.70$**.
- **Maximum Pairwise Similarity:** The highest observed Jaccard similarity between any two DEV claims is **$0.5526$** (`BENCH-JAY-003` vs `BENCH-JAY-006`).
- **Template / Phrasing Artifacts:** Domain introductory phrases (e.g. `"Under [Scheme], ..."`) appear across 31 claims in natural variation. Positive and negative claims are balanced across all schemes, preventing models from relying on scheme-name majority heuristics.
- **Leakage Verdict:** **LOW RISK**.

---

## 4. Traditional Supervised ML Experimental Protocol

### 4.1 Evaluation Framework: 5-Fold Stratified Cross-Validation on DEV
Because no independent training split exists, training supervised ML models on all 100 DEV claims would cause severe in-sample overfitting. We establish a rigorous **5-Fold Stratified Cross-Validation** protocol on the 100 DEV claims.

#### Why Standard StratifiedKFold Over GroupedKFold?
- If grouped by scheme (`GroupKFold(n_splits=5, groups=scheme)`), each fold would hold out an entire scheme (e.g. fold 0 trains on PM-KISAN, PM-JAY, PMAY-U, PMUY, and tests on CSSS).
- In such a split, the model would be tested on terms never seen during training (e.g. "scholarship", "college", "university"), transforming the benchmark into an out-of-distribution domain adaptation challenge rather than an in-domain text classification baseline.
- Therefore, **`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`** is selected as the authoritative protocol.

### 4.2 Minority Class Feasibility and Per-Fold Distribution
Despite the minority classes (`PARTIALLY_SUPPORTED` with $N=6$, `INSUFFICIENT_EVIDENCE` with $N=9$), 5-fold stratification successfully guarantees that **every training fold contains all 4 classes**, and every validation fold contains at least 1 instance of each minority class:

| Fold Index | Validation Sample Count | Training Sample Count | Validation Label Breakdown | Training Label Breakdown |
| :---: | :---: | :---: | :--- | :--- |
| **Fold 0** | 20 claims | 80 claims | 11 SUPP, 6 CONT, 2 PART, 1 INSUF | 43 SUPP, 25 CONT, 4 PART, 8 INSUF |
| **Fold 1** | 20 claims | 80 claims | 11 SUPP, 6 CONT, 1 PART, 2 INSUF | 43 SUPP, 25 CONT, 5 PART, 7 INSUF |
| **Fold 2** | 20 claims | 80 claims | 11 SUPP, 6 CONT, 1 PART, 2 INSUF | 43 SUPP, 25 CONT, 5 PART, 7 INSUF |
| **Fold 3** | 20 claims | 80 claims | 11 SUPP, 6 CONT, 1 PART, 2 INSUF | 43 SUPP, 25 CONT, 5 PART, 7 INSUF |
| **Fold 4** | 20 claims | 80 claims | 10 SUPP, 7 CONT, 1 PART, 2 INSUF | 44 SUPP, 24 CONT, 5 PART, 7 INSUF |
| **Pooled Total**| **100 claims** | — | **54 SUPP, 31 CONT, 6 PART, 9 INSUF** | — |

*Authoritative fold membership manifest generated at:* [`research/reports/step_10_1_dev_fold_manifest.json`](file:///d:/Verity%20AI/research/reports/step_10_1_dev_fold_manifest.json).

---

## 5. Traditional Feature Extraction and Classifier Configurations

### 5.1 Strict Leakage-Free Feature Extraction Design
- **Input:** Raw `claim_text` only. No scheme names, no reference dates, no metadata, no gold labels.
- **Vectorizer:** `sklearn.feature_extraction.text.TfidfVectorizer` (scikit-learn `1.7.2`).
- **Configuration:**
  - Tokenization / Pattern: Word tokens `r"(?u)\b\w+\b"`
  - Case: `lowercase=True`
  - Accent Handling: `strip_accents="unicode"`
  - N-gram Range: `(1, 2)` (Unigrams + Bigrams capture key multi-word policy terms like "free of cost", "griha pravesh", "income ceiling")
  - Minimum Document Frequency: `min_df=2` (Suppresses single-instance noise while preserving policy vocabulary)
  - Maximum Features: `max_features=500` (Restricts dimensionality to match small 80-sample training sets)
  - Scaling: `sublinear_tf=True` ($1 + \log(\text{tf})$ dampens high-frequency terms)
  - Normalization: `norm="l2"`
- **Strict Protocol Requirement:** The vectorizer must be **fitted strictly on the 80 training claims of each fold**. The 20 validation claims must be transformed using the training-fitted vectorizer. Fitting across all 100 claims before CV is strictly prohibited.

### 5.2 Traditional Classifier Hyperparameters (B1–B4)
To avoid unscientific hyperparameter overfitting on a 100-sample dataset, we define fixed, standard configurations:

1. **B1 — Logistic Regression:**  
   `LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=1000, random_state=42)`  
   *Rationale:* L2-regularized linear classifier with balanced class weighting to handle minority classes.
2. **B2 — Decision Tree:**  
   `DecisionTreeClassifier(max_depth=5, min_samples_split=4, min_samples_leaf=2, class_weight="balanced", random_state=42)`  
   *Rationale:* Tree depth restricted to 5 to prevent overfitting 80 training samples.
3. **B3 — Random Forest:**  
   `RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_split=3, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=42)`  
   *Rationale:* Ensemble averaging over 100 shallow trees.
4. **B4 — Linear Support Vector Machine:**  
   `LinearSVC(C=1.0, penalty="l2", loss="squared_hinge", class_weight="balanced", max_iter=2000, random_state=42)`  
   *Rationale:* Standard linear margin classifier for high-dimensional sparse text representations.

---

## 6. Missing-Class Limitations and Evaluation Vocabulary

### 6.1 The 4-Class Training vs 6-Class Evaluation Reality
- **Supervised Training Limitation:** The canonical DEV split contains only 4 gold-supported classes (`SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`). Ordinary supervised classifiers (B1–B4) can only predict classes present in their training data.
- **Absent Classes:** `CONFLICTING_EVIDENCE` and `TEMPORALLY_UNDETERMINED` have 0 training examples on DEV and will have **0 predicted instances**.
- **Macro F1 Dual Reporting:**
  - **Active 4-Class Macro F1:** Computed across the 4 active classes with non-zero support in DEV ground truth.
  - **Fixed 6-Class Macro F1:** Computed across all 6 classes of the full Verity AI ontology, where precision, recall, and F1 for the 2 absent classes are strictly $0.0000$ (with zero-division set to 0).
- **Generalization Limitation:** Supervised performance on DEV does **not establish 6-class generalization**. This is an intrinsic limitation of the DEV dataset, not an error of the classifiers.

---

## 7. Standalone LLM Baseline Design (B5)

- **Assigned ID:** **B5**  
- **Model Engine:** Local Ollama `qwen3:4b-instruct-2507-q4_K_M` (Exact model digest: `0edcdef34593`, 2.5 GB).  
- **Generation Parameters:** `temperature=0.0`, `max_output_tokens=4096`, `timeout=240.0`, `max_retries=0`.  
- **Information Access:**  
  - Provided: `claim_text`, canonical `scheme` name, and `reference_date`.  
  - Excluded: Zero retrieved passages, zero external documents, zero gold annotations, zero few-shot examples.  
- **Prompt Architecture:**
  ```text
  You are an expert fact-checker evaluating Indian Government Welfare Scheme claims.
  Evaluate the following claim based strictly on verified policy knowledge as of the reference date.
  
  Scheme: {scheme}
  Reference Date: {reference_date}
  Claim: {claim_text}
  
  Select exactly one verdict from:
  - SUPPORTED: The claim is completely confirmed by official policy.
  - CONTRADICTED: The claim is directly contradicted by official policy.
  - PARTIALLY_SUPPORTED: Part of the claim is true, but part is inaccurate.
  - INSUFFICIENT_EVIDENCE: There is insufficient policy evidence to verify.
  - CONFLICTING_EVIDENCE: Authoritative sources directly conflict on this claim.
  - TEMPORALLY_UNDETERMINED: The claim validity cannot be determined for the reference date.
  
  Respond in valid JSON format:
  {"verdict": "<VERDICT>", "rationale": "<EXPLANATION>"}
  ```
- **Hypothesized Failure Modes:** Tests pure parametric memory. Welfare guidelines undergo frequent amendments (e.g. PMUY subsidy renewals, PMAY-U 2.0 expansions). The standalone model is expected to suffer from temporal cutoff errors and hallucinated scheme parameters.

---

## 8. Standard RAG Baseline Design (B6)

- **Assigned ID:** **B6**  
- **Retrieval Infrastructure:** FAISS `IndexFlatIP` over the frozen 1,114-chunk corpus using `intfloat/multilingual-e5-small` (384 dimensions).  
- **Query Formulation:** Plain claim text prefixed with `"query: "`.  
- **Top-k Retrieval:** Top 3 passages ranked by dense cosine similarity (matching the C4 top-3 capacity).  
- **Excluded Verity AI Mechanisms:**  
  - No query scheme prepending or scheme isolation (A2).
  - No negative query formulation.
  - No temporal retrieval filtering against reference dates (A1).
  - No runtime scheme alias normalization (A4.1).
  - No temporal metadata fallback (A4.2).
  - No multi-stage verification pipeline (D0 statutory rules, D1 NLI claim decomposition, D2 consistency checking, D3 reliability weighting, D4 contradiction detection, D5 temporal validity evaluation, D6 consensus synthesis).  
- **Prompt Architecture:**
  ```text
  You are an AI assistant verifying claims about Indian Government Welfare Schemes.
  Read the retrieved document excerpts below and determine whether the claim is supported.
  
  [Retrieved Excerpt 1] (Source: {source_id_1})
  {chunk_text_1}
  
  [Retrieved Excerpt 2] (Source: {source_id_2})
  {chunk_text_2}
  
  [Retrieved Excerpt 3] (Source: {source_id_3})
  {chunk_text_3}
  
  Claim: {claim_text}
  Scheme: {scheme}
  Reference Date: {reference_date}
  
  Select exactly one verdict from: [SUPPORTED, CONTRADICTED, PARTIALLY_SUPPORTED, INSUFFICIENT_EVIDENCE, CONFLICTING_EVIDENCE, TEMPORALLY_UNDETERMINED].
  Respond in valid JSON format:
  {"verdict": "<VERDICT>", "rationale": "<EXPLANATION>"}
  ```
- **Hypothesized Failure Modes:** Susceptible to cross-scheme chunk pollution (retrieving PMAY guidelines for a PMUY claim) and retrieving superseded historical documents.

---

## 9. Proposed Verity AI Architecture (B7)

- **Assigned ID:** **B7**  
- **System:** Full Verity AI Evidence-Aware Verification Architecture under the authoritative **C4 Research Profile**.  
- **Active Components:** A1 (Temporal Retrieval Filtering), A2 (Cross-Scheme Isolation), A3 (Phase-Aware Contradiction), A4.1 (Runtime Alias Normalization), A4.2 (Temporal Metadata Fallback), A4.3 (Ingestion Canonicalization), D0 (Statutory Exclusion Engine), and D1–D8 verification pipeline.  
- **Historical Canonical Result:** Accuracy: **61.00%**, Balanced Accuracy: **64.49%**, Active Macro F1: **0.5371**, Fixed 6-Class Macro F1: **0.3580**, Weighted F1: **0.6228**.  
- **Protocol Requirement:** For the comparative evaluation phase, a **fresh controlled execution of B7** will be performed in identical environment conditions alongside B5 and B6 to guarantee matched-sample statistical comparability.

---

## 10. Information Access and Fairness Matrix

To ensure scientific transparency, the seven candidate systems are contrasted across 12 information access dimensions:

| Dimension | B1 (LogReg) | B2 (Tree) | B3 (Forest) | B4 (SVM) | B5 (Standalone LLM) | B6 (Standard RAG) | B7 (Verity AI C4) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **System Group** | Group A | Group A | Group A | Group A | Group B | Group B | Group B |
| **Training Data Access** | 80 claims/fold | 80 claims/fold | 80 claims/fold | 80 claims/fold | None (Zero-shot) | None (Zero-shot) | None (Zero-shot) |
| **Claim Text Access** | Yes (Lexical) | Yes (Lexical) | Yes (Lexical) | Yes (Lexical) | Yes (Semantic) | Yes (Semantic) | Yes (Decomposed) |
| **Scheme ID Access** | No | No | No | No | Yes (Prompt) | Yes (Prompt) | Yes (Isolated & Normalized) |
| **Reference Date Access** | No | No | No | No | Yes (Prompt) | Yes (Prompt) | Yes (Temporal Engine) |
| **External Document Access**| No | No | No | No | No | Yes (Top-3 Dense) | Yes (Top-3 Verified) |
| **Source Metadata Access** | No | No | No | No | No | Partial (doc_title) | Full (Registry & Dates) |
| **Pre-Trained Knowledge** | No | No | No | No | Yes (Qwen3-4B) | Yes (Qwen3-4B) | Yes (Qwen3-4B) |
| **Retrieval Filtering** | N/A | N/A | N/A | N/A | N/A | None (Unfiltered) | Scheme + Temporal |
| **Verification Logic** | None | None | None | None | None | None | Full (D0–D8 Pipeline) |
| **Evaluation Data Access** | 20 OOF/fold | 20 OOF/fold | 20 OOF/fold | 20 OOF/fold | 100 DEV claims | 100 DEV claims | 100 DEV claims |
| **Output Label Space** | 4 Active | 4 Active | 4 Active | 4 Active | 6 Classes | 6 Classes | 6 Classes |

### Group Comparison Interpretation Guidelines:
1. **Within Group B Comparisons (B7 vs B6 vs B5):** Evaluates the direct causal contribution of architectural components under identical model weights, prompts, and evaluation data.
2. **Across Group Comparisons (Group B vs Group A):** Evaluates task performance under radically different information access constraints. Group A represents the empirical baseline of how much predictive signal exists in claim surface text alone.

---

## 11. Statistical Analysis and Evaluation Methodology

### 11.1 Shared Metric Evaluation Protocol
All seven models will be evaluated using the authoritative multi-metric evaluation suite:
- **Primary Accuracy:** $\text{Accuracy} = \frac{\sum_{i=1}^N \mathbb{I}(\hat{y}_i = y_i)}{N}$
- **Balanced Accuracy:** Macro-average of recall across all classes with non-zero gold support.
- **Active 4-Class Macro F1:** Mean $F_1$ across `SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`.
- **Fixed 6-Class Macro F1:** Mean $F_1$ across all 6 classes (absent classes assigned 0.0).
- **Weighted F1:** Support-weighted $F_1$ score.
- **Safety Metrics:** False `SUPPORTED` count, `CONTRADICTED` recall, False `CONFLICTING_EVIDENCE` count.
- **Primary Traditional ML Metrics:** Evaluated from **pooled out-of-fold predictions** ($N = 100$). Unweighted fold-level averages will be reported separately to characterize fold variance.

### 11.2 Prespecified Hypotheses
1. **Primary Hypothesis 1 ($H_1$):** Verity AI (B7) significantly outperforms Standard RAG (B6) in verification accuracy on the canonical DEV benchmark.
   - Test: Exact paired two-sided McNemar test on discordant pairs ($n_{10}, n_{01}$).
   - Confidence Interval: Newcombe paired difference 95% CI + Clopper-Pearson discordance bound.
   - Nominal Significance: $\alpha = 0.05$.
2. **Primary Hypothesis 2 ($H_2$):** Verity AI (B7) significantly outperforms Standalone Qwen3-4B (B5).
   - Test: Exact paired two-sided McNemar test on discordant pairs.
   - Nominal Significance: $\alpha = 0.05$.
3. **Secondary Hypotheses ($H_3, H_4$):** Standard RAG vs Standalone LLM (B6 vs B5); Best Traditional Classifier vs Verity AI.
   - Multiplicity Correction: Benjamini-Hochberg False Discovery Rate (FDR) control at $q = 0.05$.

### 11.3 Cross-Validation Dependence Qualification
When running paired McNemar tests between pooled out-of-fold traditional ML predictions and Group B models, the 5 validation folds share $80\%$ of their training instances. This training overlap violates the independent-observation assumption of standard McNemar testing. All cross-group statistical tests will be explicitly reported as **exploratory**, accompanied by fold-level standard deviations.

---

## 12. Final TEST Protocol Planning (Future Phase 10.3)

To ensure uncompromised scientific integrity when the systems eventually evaluate the 100 reserved TEST claims:
1. **Strict Freeze Condition:** All feature extraction settings, classifier hyperparameters, prompt templates, retrieval configs, and verification thresholds must be **completely frozen before TEST split access**.
2. **Traditional ML Retraining Protocol:** Traditional classifiers (B1–B4) will be refit on all 100 DEV claims using their frozen hyperparameters, and evaluated on TEST.
3. **Zero Test Contamination Guarantee:** TEST claims will never be used for feature selection, hyperparameter tuning, prompt engineering, threshold tuning, or architecture development.

---

## 13. Repository Implementation Inventory

An inventory of existing codebase assets reveals:
- **Available Core Modules:**
  - Full Verity AI Verification Pipeline (`verity/services/verification_service.py`, `verity/verification/`)
  - Ollama LLM Client with structured JSON support (`verity/llm/ollama_client.py`)
  - FAISS Vector Store and Retriever (`verity/retrieval/vector_store.py`, `retriever.py`)
  - Scikit-Learn `1.7.2` installed in environment.
- **Required New Implementation Code (Phase 10.2):**
  - Standalone script for traditional ML 5-fold CV training and pooled evaluation (`scripts/run_traditional_baselines.py`).
  - Standalone LLM runner script (`scripts/run_standalone_llm_baseline.py`).
  - Standard RAG runner script (`scripts/run_standard_rag_baseline.py`).
  - Comparative synthesis script (`scripts/evaluate_comparative_baselines.py`).
- **Architecture Separation:** All new comparative baseline scripts will reside in `scripts/`, leaving production `verity/` architecture completely untouched.

---

## 14. Summary of Phase 10.1 Deliverables

The following authoritative reports and manifests were generated during this audit:
1. Phase 9 Final Closure: [`docs/research/phase_9_ablation_final_closure.md`](file:///d:/Verity%20AI/docs/research/phase_9_ablation_final_closure.md)
2. Comparative Design Document: [`docs/research/step_10_1_comparative_baseline_experimental_design.md`](file:///d:/Verity%20AI/docs/research/step_10_1_comparative_baseline_experimental_design.md)
3. Baseline Inventory: [`research/reports/step_10_1_baseline_inventory.json`](file:///d:/Verity%20AI/research/reports/step_10_1_baseline_inventory.json)
4. Dataset Feasibility Report: [`research/reports/step_10_1_dataset_feasibility.json`](file:///d:/Verity%20AI/research/reports/step_10_1_dataset_feasibility.json)
5. 5-Fold Stratified Manifest: [`research/reports/step_10_1_dev_fold_manifest.json`](file:///d:/Verity%20AI/research/reports/step_10_1_dev_fold_manifest.json)
6. Information Access Matrix: [`research/reports/step_10_1_information_access_matrix.csv`](file:///d:/Verity%20AI/research/reports/step_10_1_information_access_matrix.csv)
7. Candidate Model Configurations: [`research/reports/step_10_1_candidate_model_configurations.json`](file:///d:/Verity%20AI/research/reports/step_10_1_candidate_model_configurations.json)
8. Statistical Analysis Plan: [`research/reports/step_10_1_statistical_analysis_plan.json`](file:///d:/Verity%20AI/research/reports/step_10_1_statistical_analysis_plan.json)
9. Step 10.1 Audit Manifest: [`research/reports/step_10_1_audit_manifest.json`](file:///d:/Verity%20AI/research/reports/step_10_1_audit_manifest.json)

---
**Sign-off:** *Senior Machine Learning Research Engineer & Statistical Reproducibility Specialist*  
**Status:** **PHASE 10.1 EXPERIMENTAL DESIGN COMPLETE AND APPROVED**

