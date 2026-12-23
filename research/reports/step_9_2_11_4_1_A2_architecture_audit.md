# Verity AI — Step 9.2.11.4.1: A2 Scheme-Isolation Ablation Architecture Audit

**Audit Role:** Senior ML Systems Engineer & Independent Experimental-Methodology Auditor  
**Date:** November 18, 2026  
**Audited Component:** Component $A_2$ — Scheme Isolation in Evidence Retrieval  
**Subject Baseline:** Current-Code Arm A (Step 9.2.11.3.4 Canonical Reference, SHA-256: `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b`)  
**Target Benchmark:** Canonical DEV Dataset ($N = 100$ cases, SHA-256: `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2`)  
**Audit Deliverables:**
- Architecture Audit Report: [`research/reports/step_9_2_11_4_1_A2_architecture_audit.md`](file:///d:/Verity%20AI/research/reports/step_9_2_11_4_1_A2_architecture_audit.md)
- Machine-Readable Experiment Protocol: [`research/reports/step_9_2_11_4_1_A2_experiment_protocol.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_4_1_A2_experiment_protocol.json)

**Official Readiness Verdict:** **`READY WITH LIMITATIONS — EXPERIMENTAL RISKS IDENTIFIED`**

---

## 1. Executive Summary & Audit Mandate

Component $A_2$ (Scheme Isolation in Evidence Retrieval) is designed to ensure that verification decisions for a specific government scheme are substantiated exclusively by official statutory documents belonging to that scheme, preventing semantically similar passages from other welfare programs from contaminating the evidence set.

This audit evaluates the architectural readiness for a strictly controlled ablation comparing:
- **Arm A0 (Reference Control):** Scheme isolation enabled + Temporal filtering enabled.
- **Arm A2 (Ablation Intervention):** Scheme isolation disabled + Temporal filtering enabled.

### Key Audit Findings
1. **No Explicit Configuration Flag Exists Today:** Unlike temporal filtering (`enable_temporal_retrieval_filtering`) and exclusion precedence (`enable_exclusion_precedence`), scheme isolation currently possesses **no explicit boolean configuration flag** in `RetrievalConfig`, `EvidenceRetriever`, or `EvaluationConfig`.
2. **Architectural Fallback Trap Identified:** In `EvidenceRetriever._select_reference_date_aware` (line 363), target scheme inference contains a fallback:
   ```python
   target_scheme = scheme or ((raw_matches[0].metadata or {}).get("scheme") if raw_matches else None)
   ```
   **Passing `scheme=None` does NOT disable scheme isolation.** When `scheme=None`, the retriever automatically adopts the scheme of the top ANN match (`raw_matches[0]`) and partitions all remaining 24 candidates against it.
3. **Dual Facets of Scheme Context:** Scheme context operates in two distinct stages:
   - **Stage 1 (Query Formulation):** `RetrievalQueryBuilder.build` prepends `{scheme}: ` to claims that do not mention the scheme name or acronym (affects exactly **29 / 100 DEV cases**).
   - **Stage 2 (Candidate Partitioning):** `EvidenceRetriever._select_reference_date_aware` splits raw vector candidates into `primary_pool` (same scheme) and `secondary_pool` (cross-scheme), exhausting the primary pool before ever touching the secondary pool.
4. **Empirical Cross-Scheme Penetration Measurement:** An empirical scan across all 1,114 corpus chunks and 100 DEV claims reveals that **75 / 100 cases (75.0%)** contain cross-scheme candidates in their top-25 ANN search window. Without scheme isolation, cross-scheme passages would penetrate directly into the final top-3 evidence for **14 / 100 cases (14.0%)**, rising to **45.0%** in PM Ujjwala Yojana.
5. **Readiness Verdict:** **`READY WITH LIMITATIONS`**. An explicit configuration parameter (`enable_scheme_isolation: bool = True`) must be formalized in the codebase before execution to ensure that line 363's fallback does not compromise the single-variable ablation.

---

## 2. Canonical Control Baseline ($A_0$) Specification

The control reference for the $A_2$ ablation is the current-code Arm A from Step 9.2.11.3.4, verified and reconciled in Step 9.2.11.3.5 and Step 9.2.11.3.6:

```
[CONTROL BASELINE LEDGER]
Output File:             data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl
Output SHA-256:          d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b
Canonical Benchmark SHA: 2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2
Codebase Commit:         52235185be18d29d3b8a7e695b819940ece29b38
Configuration Fingerprint: ecc66bcea2705ef7
Model & Provider:        qwen3:4b-instruct-2507-q4_K_M via Ollama (Temperature = 0.0)
Verified Accuracy:       61.00% (61/100)
Balanced Accuracy:       64.49%
Active Macro F1:         0.5371
All-Class Macro F1:      0.3580
Weighted F1:             0.6228
Contradicted Recall:     83.87% (26/31)
Supported Precision:     92.59% (25/27)
```

---

## 3. Retrieval Architecture & Scheme-Isolation Implementation

### 3.1 Codebase Implementation Locations
Scheme isolation logic is concentrated entirely within `verity/retrieval/retriever.py`:

```
[RETRIEVAL CODEBASE ANATOMY]
1. verity/retrieval/retriever.py:
   - Line 149–153: EvidenceFilter.matches (scheme string equality check)
   - Line 216–225: RetrievalQueryBuilder.build (scheme prefixing logic)
   - Line 302–320: EvidenceRetriever._is_same_scheme (alias-aware scheme matching)
   - Line 362–370: EvidenceRetriever._select_reference_date_aware (pool partitioning)
   - Line 411–458: Candidate selection multi-pass loop (primary_pool -> secondary_pool)
   - Line 521–533: EvidenceRetriever.retrieve_evidence (candidate window expansion to 25)
2. verity/services/verification_service.py:
   - Line 604, 610: verification loop passes scheme=scheme to evidence_retriever
3. verity/evaluation/eval_runner.py:
   - Line 500, 514: passes record.scheme to verification_service.verify_answer
```

### 3.2 Scheme String Normalization & Alias Mapping
In `EvidenceRetriever._is_same_scheme(meta_scheme, target_scheme)`:
- Both strings are stripped and converted to lowercase.
- Direct equality and substring inclusion (`m in t` or `t in m`) are evaluated.
- Canonical government acronym aliases are resolved:
  - `"pm-kisan"`: `["pm kisan", "pmkisan"]`
  - `"pm-jay"`: `["pmjay", "ayushman bharat"]`
  - `"pmay-u"`: `["pmayu", "pm awas yojana urban", "pm awas urban"]`
  - `"pmuy"`: `["pm ujjwala", "ujjwala"]`
  - `"csss"`: `["scholarship", "nsp"]`

### 3.3 The Pool Partitioning & Priority Hierarchy
In `_select_reference_date_aware`:
```python
# 1. Scheme isolation: prioritize same-scheme candidates first
target_scheme = scheme or ((raw_matches[0].metadata or {}).get("scheme") if raw_matches else None)
if target_scheme:
    primary_pool = [m for m in raw_matches if cls._is_same_scheme((m.metadata or {}).get("scheme"), target_scheme)]
    secondary_pool = [m for m in raw_matches if not cls._is_same_scheme((m.metadata or {}).get("scheme"), target_scheme)]
else:
    primary_pool = list(raw_matches)
    secondary_pool = []
```

The selection loop processes `primary_pool` first across four passes:
1. **Pass 1:** Applicable candidates (temporally valid) respecting source diversity (`limit_per_source = max(1, top_k // 2)`).
2. **Pass 2:** Applicable candidates relaxing source diversity within `primary_pool`.
3. **Pass 3:** Future candidates (temporally post-dated) respecting source diversity.
4. **Pass 4:** Future candidates relaxing source diversity within `primary_pool`.

**Critical Architectural Insight:** `secondary_pool` (cross-scheme candidates) is **never examined** unless `len(selected) < top_k` after exhausting all four passes of `primary_pool`. In DEV evaluation ($N=100$), all five schemes have substantial document indexing ($\ge 10$ chunks each), meaning cross-scheme chunks are **100% excluded** from the final evidence under Arm A0.

---

## 4. Empirical Cross-Scheme Penetration Measurement

To quantify the latent pressure of cross-scheme evidence in the vector index, an automated audit evaluated all 100 DEV claims against the 1,114 indexed chunks:

| Scheme Name | DEV Cases | Cases with Cross-Scheme in Top-25 | Cross-Scheme in Top-25 Rate | Cases with Cross-Scheme Penetrating Top-3 | Direct Top-3 Penetration Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ayushman Bharat PM-JAY** | 20 | 20 | 100.0% | 1 | 5.0% |
| **PM-KISAN** | 20 | 15 | 75.0% | 1 | 5.0% |
| **PM Awas Yojana Urban (PMAY-U)** | 20 | 2 | 10.0% | 0 | 0.0% |
| **PM Ujjwala Yojana (PMUY)** | 20 | 20 | 100.0% | 9 | **45.0%** |
| **NSP — CSSS** | 20 | 18 | 90.0% | 3 | **15.0%** |
| **Total Full DEV Split** | **100** | **75** | **75.0%** | **14** | **14.0%** |

### Key Empirical Findings
1. **High Latent Cross-Scheme Density:** For 75 out of 100 claims (75%), dense semantic search retrieves chunks from other government programs into the top-25 candidate pool.
2. **Acute Vulnerability in PMUY:** In PM Ujjwala Yojana, 9 out of 20 cases (45%) have cross-scheme chunks with higher raw cosine similarity than legitimate PMUY chunks. General welfare terminology (BPL, SECC, Aadhaar linkage, woman-headed household) causes PMAY-U and PM-KISAN chunks to rank highly.
3. **Severe Vulnerability in CSSS:** In 3 cases, higher-education reservation and general DBT rules from other schemes outscore specific scholarship quota guidelines.

---

## 5. Confounder Analysis & Experimental Risks

### 5.1 The Line 363 Fallback Risk
In `EvidenceRetriever._select_reference_date_aware`:
```python
target_scheme = scheme or ((raw_matches[0].metadata or {}).get("scheme") if raw_matches else None)
```
If an experimenter attempts to disable scheme isolation simply by passing `scheme=None`, the retriever will inspect `raw_matches[0]`, extract its scheme (e.g. `'PM-KISAN'`), and partition the remaining 24 matches against `'PM-KISAN'`. This would result in an **accidental pseudo-isolation** rather than an unisolated retrieval.

### 5.2 Query Prefixing vs Candidate Partitioning
In `RetrievalQueryBuilder.build`:
- For claims that do not contain the scheme name, line 216 prepends `{scheme}: {claim_text}`.
- This applies to exactly **29 / 100 DEV cases** (1 in PM-JAY, 17 in PMAY-U, 11 in PMUY).
- **Confounder:** If query prefixing is disabled alongside candidate partitioning, the ablation conflates **dense query reformulation** with **post-search candidate pooling**.
- **Auditor Mandate:** The primary ablation ($A_2$) must isolate **candidate pool partitioning** by keeping the dense query embedding identical, while allowing all 25 raw matches to compete on cosine similarity.

### 5.3 Interaction with Source Diversity
In Arm A0, source diversity (`limit_per_source = 1`) operates *within* the primary scheme first. When scheme isolation is disabled, source diversity operates *globally* across all schemes in Pass 1. A secondary scheme source could occupy a diversity slot, displacing a valid secondary source from the primary scheme.

---

## 6. The Controlled $A_2$ Experimental Design

To isolate Component $A_2$ as a single, unconfounded variable, the experiment must compare two strictly paired arms:

### 6.1 Experimental Configurations

```
                                [EXPERIMENTAL ARM MATRIX]
Configuration Parameter             Arm A0 (Control Reference)       Arm A2 (Ablation Intervention)
---------------------------------------------------------------------------------------------------
Codebase Commit                     52235185be18d29d3b8a7e695b819940ece29b38  [IDENTICAL]
Benchmark Split                     DEV (N = 100 cases)                       [IDENTICAL]
LLM Provider & Model                qwen3:4b-instruct via Ollama (Temp = 0.0) [IDENTICAL]
Vector Store & Embedder             multilingual-e5-small (Dim = 384)         [IDENTICAL]
Candidate Pool Window (fetch_k)     25 candidates (max(k*6, 25))              [IDENTICAL]
Top-N Final Evidence (k)            3 passages                                [IDENTICAL]
Temporal Retrieval Filtering        ENABLED (True)                            [IDENTICAL]
D.0 Exclusion Precedence            ENABLED (True)                            [IDENTICAL]
Compact Schema & Prompts            ENABLED (7f17c123e742fd24)                [IDENTICAL]
---------------------------------------------------------------------------------------------------
Scheme Candidate Partitioning       ENABLED (True)                            DISABLED (False)
Target Pool Structure               primary_pool -> secondary_pool            single un-isolated pool
```

### 6.2 Required Codebase Parameterization
Before executing Step 9.2.11.4.2, the codebase must explicitly support:
1. `enable_scheme_isolation: bool = True` added to:
   - `verity.config.RetrievalConfig` (default: `True`)
   - `verity.retrieval.retriever.EvidenceRetriever.__init__` (default: `True`)
   - `verity.retrieval.retriever.EvidenceRetriever._select_reference_date_aware` (default: `True`)
   - `verity.evaluation.eval_runner_schema.EvaluationConfig` (default: `True`)
2. In `_select_reference_date_aware`:
   ```python
   if enable_scheme_isolation and target_scheme:
       primary_pool = [m for m in raw_matches if cls._is_same_scheme((m.metadata or {}).get("scheme"), target_scheme)]
       secondary_pool = [m for m in raw_matches if not cls._is_same_scheme((m.metadata or {}).get("scheme"), target_scheme)]
   else:
       primary_pool = list(raw_matches)
       secondary_pool = []
   ```
3. When `enable_scheme_isolation=False`, the configuration fingerprint must reflect this change to preserve cryptographic provenance.

---

## 7. Mandatory Execution & Provenance Ledger

During the execution of Arm A2, the runner must record and preserve:
1. `case_id`, `scheme`, and canonical `expected_category`.
2. Exact top-25 raw candidate chunk IDs, raw cosine similarity scores, and metadata schemes.
3. Final top-3 selected evidence IDs, source IDs, page numbers, and scheme tags.
4. Cross-scheme evidence penetration flag (`has_cross_scheme_evidence: bool`).
5. Extracted subclaims, Stage C4 matching labels, and confidence scores.
6. Execution latency, token counts, and final predicted category.

---

## 8. Evaluation & Independent Metric Plan

The post-execution audit must independently reconstruct:
1. **Dual-Denominator Accuracy:** Completed cases ($N_{\text{comp}}$) and full cohort ($N=100$).
2. **Classification Metrics:** Balanced accuracy, Active Macro F1, 6-class Macro F1, Weighted F1, Per-class Precision/Recall/F1.
3. **Safety Critical Metrics:** Contradicted Recall and False-Positive SUPPORTED rate on gold CONTRADICTED claims.
4. **Statistical Significance Testing:**
   - Paired contingency table ($a, b, c, d$).
   - Exact two-tailed McNemar test.
   - 95% Wald / Wilson score confidence interval for the paired accuracy difference.
5. **Cross-Scheme Penetration Metrics:** Exact count of claims where cross-scheme chunks entered the top-3 evidence set, correlated with prediction flips.

---

## 9. Final Readiness Verdict & Recommendations

```
================================================================================
FINAL VERDICT:
READY WITH LIMITATIONS — EXPERIMENTAL RISKS IDENTIFIED
================================================================================
```

### Recommendation for Step 9.2.11.4.2 Execution
1. **Implement Explicit Switch:** Introduce `enable_scheme_isolation: bool = True` to `RetrievalConfig`, `EvidenceRetriever`, and `EvaluationConfig`.
2. **Bypass Line 363 Fallback:** Ensure `enable_scheme_isolation=False` sets `primary_pool = list(raw_matches)` and bypasses the `raw_matches[0]` fallback.
3. **Execute Paired Run:** Run all 100 DEV cases to generate `eval_dev_ollama_100case_step_9_2_11_4_2_A2_scheme_isolation.jsonl`.
4. **Compare Strictly Against Arm A0:** Evaluate against current-code Arm A (`eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`).

*Signed,*  
**Senior ML Systems Engineer & Independent Experimental-Methodology Auditor**  
*Verity AI Research & Verification Team*

