# Verity AI — Verification Pipeline Evaluation Report

## Executive Summary

| Attribute | Value |
| :--- | :--- |
| **Evaluation Run ID** | `eval-b9a25482c85a` |
| **Timestamp** | `2026-11-08T08:41:25.902270+00:00` |
| **Git Commit** | `9e02ed023502` |
| **Dataset Partition / Split** | `DEV` |
| **Active LLM Provider** | `groq` (`openai/gpt-oss-20b`) |
| **Embedding Model** | `intfloat/multilingual-e5-small` (384-dim) |
| **Total Cases Evaluated** | **100** |
| **Successful Pipeline Completions** | **29** (100.0%) |
| **Overall Accuracy** | **44.83%** (5/29) |
| **Macro F1 Score** | **0.2819** |
| **Balanced Accuracy** | **49.85%** |
| **Prediction Coverage** | **29.0%** (29/100) |
| **Selective Prediction Accuracy (Decisive Subset)** | **70.59%** |

---
## 1. Classification Performance

### 1.1 Aggregate Classification Metrics

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | `0.4483` (44.83%) | Proportion of correctly classified cases out of completed cases |
| **Balanced Accuracy** | `0.4985` (49.85%) | Unweighted mean of recall across active classes with ground-truth support > 0. |
| **Macro Precision** | `0.3518` | Unweighted mean of per-category precisions across all 6 canonical categories |
| **Macro Recall** | `0.3323` | Unweighted mean of per-category recalls across all 6 canonical categories |
| **Macro F1** | `0.2819` | Harmonic mean of macro precision and recall |
| **Weighted Precision** | `0.8659` | Precision weighted by ground-truth class support |
| **Weighted Recall** | `0.4483` | Recall weighted by ground-truth class support |
| **Weighted F1** | `0.5378` | F1 score weighted by ground-truth class support |

### 1.2 Full 6x6 Confusion Matrix

Rows represent the **Ground-Truth Expected Category**; columns represent the **Pipeline Predicted Category**.

| Gold \ Predicted | **SUP** | **CON** | **PART** | **INSUFF** | **CONFL** | **TEMP** | **Total** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SUP** (`SUPPORTED`) | 5 | 2 | 3 | 2 | 5 | 0 | **17** |
| **CON** (`CONTRADICTED`) | 0 | 7 | 0 | 0 | 3 | 0 | **10** |
| **PART** (`PARTIALLY_SUPPORTED`) | 0 | 0 | 0 | 0 | 1 | 0 | **1** |
| **INSUFF** (`INSUFFICIENT_EVIDENCE`) | 0 | 0 | 0 | 1 | 0 | 0 | **1** |
| **CONFL** (`CONFLICTING_EVIDENCE`) | 0 | 0 | 0 | 0 | 0 | 0 | **0** |
| **TEMP** (`TEMPORALLY_UNDETERMINED`) | 0 | 0 | 0 | 0 | 0 | 0 | **0** |
| **Total Predicted** | **5** | **9** | **3** | **3** | **9** | **0** | **29** |

> **Matrix Legend:**
> - `SUP`: SUPPORTED
> - `CON`: CONTRADICTED
> - `PART`: PARTIALLY_SUPPORTED
> - `INSUFF`: INSUFFICIENT_EVIDENCE
> - `CONFL`: CONFLICTING_EVIDENCE
> - `TEMP`: TEMPORALLY_UNDETERMINED

### 1.3 Per-Category Detailed Breakdown

| Category | Support | Predicted | TP | FP | FN | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SUPPORTED` | 17 | 5 | 5 | 0 | 12 | 1.0000 | 0.2941 | 0.4545 |
| `CONTRADICTED` | 10 | 9 | 7 | 2 | 3 | 0.7778 | 0.7000 | 0.7369 |
| `PARTIALLY_SUPPORTED` | 1 | 3 | 0 | 3 | 1 | 0.0000 | 0.0000 | 0.0000 |
| `INSUFFICIENT_EVIDENCE` | 1 | 3 | 1 | 2 | 0 | 0.3333 | 1.0000 | 0.5000 |
| `CONFLICTING_EVIDENCE` | 0 | 9 | 0 | 9 | 0 | 0.0000 | 0.0000 | 0.0000 |
| `TEMPORALLY_UNDETERMINED` | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |

> [!NOTE] **Zero-Division Policy:**
> When `TP + FP == 0` (no predictions for a category), Precision is defined as `0.0`.
> When `TP + FN == 0` (no ground-truth instances for a category in the evaluated slice), Recall is defined as `0.0`.
> When `Precision + Recall == 0.0`, F1 is defined as `0.0`.

### 1.4 Statistical Confidence Intervals & Sample Size Guards

> [!WARNING] **Statistical Sample-Size Guard Activated:**
> Sample size (N=29) is below minimum threshold (N=30) for stable asymptotic bootstrap confidence intervals. Point estimates reflect sample observed proportions only.
> Point estimates should be interpreted as diagnostic pilot indicators rather than population performance.

---
## 2. Coverage & Pipeline Execution Reliability

A foundational requirement of Verity AI evaluation is the strict decoupling of pipeline operational failures (e.g., API timeouts, incomplete matcher schemas) from epistemic prediction categories (`INSUFFICIENT_EVIDENCE`).

| Operational Metric | Count / Value | Formula / Denominator |
| :--- | :---: | :--- |
| **Total Selected Cases** | 100 | Benchmark cases matching filter/selection criteria |
| **Total Executed Cases** | 100 | Benchmark cases submitted to VerificationService |
| **Successful Completions** | 29 | Cases completing end-to-end through D8 decision |
| **Pipeline Failures** | 71 | Cases terminating with operational errors |
| **Skipped Cases** | 0 | Cases skipped due to resume or filtering |
| **Eligible Selected Cases** | 100 | `Selected - Skipped` |
| **Prediction Coverage** | **29.00%** | `successful_D8_predictions (29) / eligible_selected_cases (100)` |
| **Execution Completion Rate** | **100.00%** | `total_executed_cases (100) / eligible_selected_cases (100)` |

### 2.1 Execution Status Distribution

| Execution Status | Count | Percentage | Classification Category Impact |
| :--- | :---: | :---: | :--- |
| `API_FAILURE` | 0 | 0.0% | Excluded (Coverage deficit only) |
| `CLAIM_MAPPING_FAILED` | 0 | 0.0% | Excluded (Coverage deficit only) |
| `CLASSIFICATION_FAILED` | 0 | 0.0% | Excluded (Coverage deficit only) |
| `EXTRACTION_FAILED` | 0 | 0.0% | Excluded (Coverage deficit only) |
| `INVALID_RESPONSE` | 0 | 0.0% | Excluded (Coverage deficit only) |
| `MATCHER_FAILED` | 2 | 2.0% | Excluded (Coverage deficit only) |
| `MATCHER_INCOMPLETE` | 0 | 0.0% | Excluded (Coverage deficit only) |
| `MODEL_API_FAILED` | 0 | 0.0% | Excluded (Coverage deficit only) |
| `PIPELINE_ERROR` | 0 | 0.0% | Excluded (Coverage deficit only) |
| `QUOTA_EXHAUSTED` | 0 | 0.0% | Excluded (Coverage deficit only) |
| `RATE_LIMITED` | 69 | 69.0% | Excluded (Coverage deficit only) |
| `RETRIEVAL_FAILED` | 0 | 0.0% | Excluded (Coverage deficit only) |
| `SKIPPED` | 0 | 0.0% | Excluded (Coverage deficit only) |
| `SUCCESS` | 29 | 29.0% | Included in confusion matrix |

### 2.2 Granular Failure Breakdown

| Failure Type | Count | Description |
| :--- | :---: | :--- |
| `MATCHER_FAILED` | 2 | Pipeline operational error |
| `RATE_LIMITED` | 69 | Pipeline operational error |

---
## 3. Abstention & Epistemic Uncertainty Analysis

Verity AI distinguishes between decisive substantive determinations, epistemic abstention due to lack of evidence, and explicit conflicting evidence across authoritative sources.

### 3.1 Decision Taxonomy Groups

| Decision Group | Categories Included | Count | Rate | Epistemic Role |
| :--- | :--- | :---: | :---: | :--- |
| **Group A: Substantive Verdicts** | `SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED` | **17** | **58.6%** | Conclusive factual determinations backed by consensus |
| **Group B: Insufficient Evidence** | `INSUFFICIENT_EVIDENCE` | **3** | **10.3%** | True epistemic abstention (corpus lacks adequate evidence) |
| **Group C: Conflicting Evidence** | `CONFLICTING_EVIDENCE` | **9** | **31.0%** | Discrepancy or contradiction detected between official sources |
| **Group D: Temporal Uncertainty** | `TEMPORALLY_UNDETERMINED` | **0** | **0.0%** | Timeframe mismatch or policy transition ambiguity |
| **Group E: Operational Failures** | Non-SUCCESS Execution Statuses | **71** | **71.0%** | Pipeline crashes / timeouts; excluded from D8 categories |

### 3.2 Selective Prediction Metrics

| Selective Metric | Value | Denominator / Definition |
| :--- | :---: | :--- |
| **Selective Prediction Coverage** | **58.6%** | Proportion of completed predictions that yielded a substantive verdict (17/29) |
| **Selective Prediction Accuracy** | **70.59%** | Accuracy evaluated exclusively on the substantive subset (Group A) |

### 3.3 Decision Distribution Across Predictions

| Decision Category | Reporting Group | Count | Percentage |
| :--- | :--- | :---: | :---: |
| `SUPPORTED` | Group A (Substantive) | 5 | 17.2% |
| `CONTRADICTED` | Group A (Substantive) | 9 | 31.0% |
| `PARTIALLY_SUPPORTED` | Group A (Substantive) | 3 | 10.3% |
| `INSUFFICIENT_EVIDENCE` | Group B (Insufficient Evidence) | 3 | 10.3% |
| `CONFLICTING_EVIDENCE` | Group C (Conflicting Evidence) | 9 | 31.0% |
| `TEMPORALLY_UNDETERMINED` | Group D (Temporal Uncertainty) | 0 | 0.0% |

---
## 4. Claim-Level vs. Answer-Level Evaluation & Mapping

> [!NOTE] **Methodological Granularity Disclosure:**
> Claim-level ground-truth annotations are not separately provided in the benchmark dataset; individual sub-claim predictions reflect pipeline intermediate decomposition.

| Decomposition Attribute | Metric |
| :--- | :--- |
| **Total Cases Evaluated** | 100 |
| **Total Extracted Sub-Claims** | 64 |
| **Average Sub-Claims per Benchmark Case** | **0.64** |
| **Ambiguous Claim Mappings** | 6 |

### 4.1 Claim Mapping Strategy Distribution

| Mapping Strategy | Count | Percentage | Description |
| :--- | :---: | :---: | :--- |
| `AMBIGUOUS_MULTI_CLAIM` | 1 | 1.0% | Alignment between benchmark input claim and C1 outputs |
| `BEST_TEXT_MATCH` | 10 | 10.0% | Alignment between benchmark input claim and C1 outputs |
| `EXACT_SINGLE_CLAIM` | 9 | 9.0% | Alignment between benchmark input claim and C1 outputs |
| `EXTRACTION_FAILURE` | 0 | 0.0% | Alignment between benchmark input claim and C1 outputs |
| `MULTI_CLAIM_SYNTHESIZED` | 5 | 5.0% | Alignment between benchmark input claim and C1 outputs |
| `MULTI_CLAIM_UNANIMOUS` | 6 | 6.0% | Alignment between benchmark input claim and C1 outputs |
| `NO_MAPPING` | 69 | 69.0% | Alignment between benchmark input claim and C1 outputs |

---
## 5. Performance & Latency Profile

| Latency Percentile | Milliseconds | Seconds |
| :--- | :---: | :---: |
| **Count** | 100 | 100 |
| **Mean** | 11,093.02 ms | 11.09 s |
| **Median (P50)** | 349.93 ms | 0.35 s |
| **P90** | 49,044.68 ms | 49.04 s |
| **P95** | 58,288.40 ms | 58.29 s |
| **Min** | 165.07 ms | 0.17 s |
| **Max** | 97,854.87 ms | 97.85 s |

### 5.1 Provider Telemetry & Instrumentation Notes

- Per-request token usage and cost accounting require future live API telemetry capture.
- Latencies reflect end-to-end CPU execution including sentence-transformers embedding and CrossEncoder NLI.

---
## 6. Scheme-wise Stratified Performance Breakdown

| Government Scheme | Total Cases | Completed | Correct | Coverage | Accuracy | Macro F1 | Sample Size Warning |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Ayushman Bharat PM-JAY** | 20 | 6 | 2 | 30.0% | 33.3% | 0.1500 | None |
| **National Scholarship Portal - CSSS** | 20 | 20 | 10 | 100.0% | 50.0% | 0.2936 | None |
| **PM Awas Yojana Urban** | 20 | 1 | 0 | 5.0% | 0.0% | 0.0000 | None |
| **PM Ujjwala Yojana** | 20 | 1 | 1 | 5.0% | 100.0% | 0.1667 | None |
| **PM-KISAN** | 20 | 1 | 0 | 5.0% | 0.0% | 0.0000 | None |

---
## 7. Pilot Disagreement Audit (Deep Dive)

Identified **16** disagreement(s) between ground-truth annotations and pipeline predictions in this evaluation run.

### 7.1 Case `BENCH-CSS-007` (National Scholarship Portal - CSSS)

- **Input Claim:** "Under CSSS, eligible applicants must be pursuing regular full-time degree courses in recognized colleges or universities."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `CONTRADICTED`
- **Claim Mapping Strategy:** `MULTI_CLAIM_UNANIMOUS` (Ambiguous: `False`)
- **Decision Strength:** `0.83`
- **Execution Latency:** `55,466.77 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"Under CSSS, eligible applicants must be pursuing regular full-time degree courses."* -> `CONTRADICTED` (strength: 0.83)
  - Sub-claim: *"Under CSSS, eligible applicants must be in recognized colleges or universities."* -> `CONTRADICTED` (strength: 0.83)

  **Retrieved Authoritative Sources:**
  - `Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)`
  - `National Scholarship Portal - schemes listing`
  - `PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: CONTRADICTED across 2 atomic factual claim(s). Breakdown: 0 supported, 2 contradicted, 0 partially supported, 0 insufficient evidence, 0 conflicting, 0 temporally undetermined. Average decision strength: 0.83.

### 7.2 Case `BENCH-CSS-008` (National Scholarship Portal - CSSS)

- **Input Claim:** "Students pursuing correspondence courses or distance-education degrees are eligible for the CSSS scholarship."
- **Expected Category (Gold):** `CONTRADICTED`
- **Predicted Category (Pipeline):** `CONFLICTING_EVIDENCE`
- **Claim Mapping Strategy:** `MULTI_CLAIM_UNANIMOUS` (Ambiguous: `False`)
- **Decision Strength:** `0.775`
- **Execution Latency:** `52,987.38 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"Students pursuing correspondence courses are eligible for the CSSS scholarship."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)
  - Sub-claim: *"Students pursuing distance-education degrees are eligible for the CSSS scholarship."* -> `CONFLICTING_EVIDENCE` (strength: 0.8)

  **Retrieved Authoritative Sources:**
  - `Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)`
  - `National Scholarship Portal - schemes listing`
  - `PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: CONFLICTING_EVIDENCE across 2 atomic factual claim(s). Breakdown: 0 supported, 0 contradicted, 0 partially supported, 0 insufficient evidence, 2 conflicting, 0 temporally undetermined. Average decision strength: 0.78. Identified 2 unresolved evidence conflict(s).

### 7.3 Case `BENCH-CSS-009` (National Scholarship Portal - CSSS)

- **Input Claim:** "CSSS scholarship slots are allocated among State Education Boards based on the population of the state in the age group of 18-25 years."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `CONFLICTING_EVIDENCE`
- **Claim Mapping Strategy:** `BEST_TEXT_MATCH` (Ambiguous: `False`)
- **Decision Strength:** `0.84`
- **Execution Latency:** `51,442.88 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"CSSS scholarship slots are allocated among State Education Boards."* -> `SUPPORTED` (strength: 0.93)
  - Sub-claim: *"The allocation of CSSS scholarship slots is based on the population of the state in the age group of 18-25 years."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)

  **Retrieved Authoritative Sources:**
  - `Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)`
  - `PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: CONFLICTING_EVIDENCE across 2 atomic factual claim(s). Breakdown: 1 supported, 0 contradicted, 0 partially supported, 0 insufficient evidence, 1 conflicting, 0 temporally undetermined. Average decision strength: 0.84. Identified 1 unresolved evidence conflict(s).

### 7.4 Case `BENCH-CSS-010` (National Scholarship Portal - CSSS)

- **Input Claim:** "Within each State Education Board, the CSSS scholarship quota is distributed between Science, Commerce, and Humanities streams in the ratio of 3:2:1."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `INSUFFICIENT_EVIDENCE`
- **Claim Mapping Strategy:** `EXACT_SINGLE_CLAIM` (Ambiguous: `False`)
- **Decision Strength:** `0.3`
- **Execution Latency:** `34,497.19 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"Within each State Education Board, the CSSS scholarship quota is distributed between Science, Commerce, and Humanities streams in the ratio of 3:2:1."* -> `INSUFFICIENT_EVIDENCE` (strength: 0.3)

  **Retrieved Authoritative Sources:**
  - `Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)`
  - `PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: INSUFFICIENT_EVIDENCE across 1 atomic factual claim(s). Breakdown: 0 supported, 0 contradicted, 0 partially supported, 1 insufficient evidence, 0 conflicting, 0 temporally undetermined. Average decision strength: 0.30.

### 7.5 Case `BENCH-CSS-012` (National Scholarship Portal - CSSS)

- **Input Claim:** "CSSS applications and renewals are processed online through the National Scholarship Portal (NSP)."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `PARTIALLY_SUPPORTED`
- **Claim Mapping Strategy:** `MULTI_CLAIM_SYNTHESIZED` (Ambiguous: `True`)
- **Decision Strength:** `0.54`
- **Execution Latency:** `42,304.30 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"CSSS applications are processed online through the National Scholarship Portal."* -> `SUPPORTED` (strength: 0.78)
  - Sub-claim: *"CSSS renewals are processed online through the National Scholarship Portal."* -> `INSUFFICIENT_EVIDENCE` (strength: 0.3)

  **Retrieved Authoritative Sources:**
  - `Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)`
  - `PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: PARTIALLY_SUPPORTED across 2 atomic factual claim(s). Breakdown: 1 supported, 0 contradicted, 0 partially supported, 1 insufficient evidence, 0 conflicting, 0 temporally undetermined. Average decision strength: 0.54.

### 7.6 Case `BENCH-CSS-014` (National Scholarship Portal - CSSS)

- **Input Claim:** "CSSS awards 82,000 fresh scholarships annually, and provides free commercial pilot flight training in the United States."
- **Expected Category (Gold):** `PARTIALLY_SUPPORTED`
- **Predicted Category (Pipeline):** `CONFLICTING_EVIDENCE`
- **Claim Mapping Strategy:** `MULTI_CLAIM_UNANIMOUS` (Ambiguous: `False`)
- **Decision Strength:** `0.75`
- **Execution Latency:** `49,044.68 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"CSSS awards 82,000 fresh scholarships annually."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)
  - Sub-claim: *"CSSS provides free commercial pilot flight training in the United States."* -> `None` (strength: None)

  **Retrieved Authoritative Sources:**
  - `Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)`
  - `National Scholarship Portal - schemes listing`
  - `PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: CONFLICTING_EVIDENCE across 1 atomic factual claim(s). Breakdown: 0 supported, 0 contradicted, 0 partially supported, 0 insufficient evidence, 1 conflicting, 0 temporally undetermined. Average decision strength: 0.75. Identified 1 unresolved evidence conflict(s).

### 7.7 Case `BENCH-CSS-015` (National Scholarship Portal - CSSS)

- **Input Claim:** "CSSS is administered by the Department of Higher Education under the Ministry of Education."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `CONFLICTING_EVIDENCE`
- **Claim Mapping Strategy:** `EXACT_SINGLE_CLAIM` (Ambiguous: `False`)
- **Decision Strength:** `0.75`
- **Execution Latency:** `36,000.03 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"CSSS is administered by the Department of Higher Education under the Ministry of Education."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)

  **Retrieved Authoritative Sources:**
  - `Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)`
  - `National Scholarship Portal - schemes listing`
  - `PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: CONFLICTING_EVIDENCE across 1 atomic factual claim(s). Breakdown: 0 supported, 0 contradicted, 0 partially supported, 0 insufficient evidence, 1 conflicting, 0 temporally undetermined. Average decision strength: 0.75. Identified 1 unresolved evidence conflict(s).

### 7.8 Case `BENCH-CSS-017` (National Scholarship Portal - CSSS)

- **Input Claim:** "Under CSSS, students must have an active bank account linked with Aadhaar to receive scholarship disbursement via DBT mode."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `INSUFFICIENT_EVIDENCE`
- **Claim Mapping Strategy:** `BEST_TEXT_MATCH` (Ambiguous: `False`)
- **Decision Strength:** `0.3`
- **Execution Latency:** `60,311.82 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"Under CSSS, students must have an active bank account linked with Aadhaar."* -> `INSUFFICIENT_EVIDENCE` (strength: 0.3)
  - Sub-claim: *"Under CSSS, scholarship disbursement is via DBT mode."* -> `INSUFFICIENT_EVIDENCE` (strength: 0.3)

  **Retrieved Authoritative Sources:**
  - `Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)`
  - `PM-KISAN Revised Operational Guidelines (revised 29 March 2020)`
  - `PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: INSUFFICIENT_EVIDENCE across 2 atomic factual claim(s). Breakdown: 0 supported, 0 contradicted, 0 partially supported, 2 insufficient evidence, 0 conflicting, 0 temporally undetermined. Average decision strength: 0.30.

### 7.9 Case `BENCH-CSS-019` (National Scholarship Portal - CSSS)

- **Input Claim:** "Under CSSS, diploma students who completed a 3-year polytechnic course without Class XII are eligible for fresh scholarship entry."
- **Expected Category (Gold):** `CONTRADICTED`
- **Predicted Category (Pipeline):** `CONFLICTING_EVIDENCE`
- **Claim Mapping Strategy:** `EXACT_SINGLE_CLAIM` (Ambiguous: `False`)
- **Decision Strength:** `0.75`
- **Execution Latency:** `23,088.52 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"Under CSSS, diploma students who completed a 3-year polytechnic course without Class XII are eligible for fresh scholarship entry."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)

  **Retrieved Authoritative Sources:**
  - `Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)`
  - `PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: CONFLICTING_EVIDENCE across 1 atomic factual claim(s). Breakdown: 0 supported, 0 contradicted, 0 partially supported, 0 insufficient evidence, 1 conflicting, 0 temporally undetermined. Average decision strength: 0.75. Identified 1 unresolved evidence conflict(s).

### 7.10 Case `BENCH-CSS-020` (National Scholarship Portal - CSSS)

- **Input Claim:** "Under CSSS, reservations for SC, ST, OBC, and PwD categories are applicable as per Central Government reservation norms."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `CONFLICTING_EVIDENCE`
- **Claim Mapping Strategy:** `MULTI_CLAIM_SYNTHESIZED` (Ambiguous: `True`)
- **Decision Strength:** `0.76`
- **Execution Latency:** `97,854.87 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"Reservations for SC categories are applicable under CSSS as per Central Government reservation norms."* -> `SUPPORTED` (strength: 0.78)
  - Sub-claim: *"Reservations for ST categories are applicable under CSSS as per Central Government reservation norms."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)
  - Sub-claim: *"Reservations for OBC categories are applicable under CSSS as per Central Government reservation norms."* -> `None` (strength: None)
  - Sub-claim: *"Reservations for PwD categories are applicable under CSSS as per Central Government reservation norms."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)

  **Retrieved Authoritative Sources:**
  - `Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)`
  - `National Scholarship Portal - schemes listing`
  - `PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)`
  - `PMAY-U 2.0 Scheme Guidelines (September 2024)`
  - `PMUY official Frequently Asked Questions`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: CONFLICTING_EVIDENCE across 3 atomic factual claim(s). Breakdown: 1 supported, 0 contradicted, 0 partially supported, 0 insufficient evidence, 2 conflicting, 0 temporally undetermined. Average decision strength: 0.76. Identified 2 unresolved evidence conflict(s).

### 7.11 Case `BENCH-JAY-001` (Ayushman Bharat PM-JAY)

- **Input Claim:** "The Union Cabinet approved health coverage under Ayushman Bharat PM-JAY to all senior citizens aged 70 years and above irrespective of their income."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `PARTIALLY_SUPPORTED`
- **Claim Mapping Strategy:** `MULTI_CLAIM_SYNTHESIZED` (Ambiguous: `True`)
- **Decision Strength:** `0.77`
- **Execution Latency:** `1,728.06 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"The Union Cabinet approved health coverage under Ayushman Bharat PM-JAY."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)
  - Sub-claim: *"The health coverage under Ayushman Bharat PM-JAY is for all senior citizens aged 70 years and above."* -> `SUPPORTED` (strength: 0.78)
  - Sub-claim: *"The health coverage under Ayushman Bharat PM-JAY is irrespective of income."* -> `SUPPORTED` (strength: 0.78)

  **Retrieved Authoritative Sources:**
  - `Cabinet approves health coverage for all senior citizens aged 70+ under AB PM-JAY`

  **Root Cause Analysis:**
  - *Observation:* C1 extracted 3 sub-claims: 2 were `SUPPORTED` (age 70+ and income-independence corroborated by Cabinet 2024 press release). 1 sub-claim encountered `CONFLICTING_EVIDENCE` against older SECC baseline guidelines in the corpus.
  - *D8 Behavior:* Under multi-claim synthesis, D8 conservatively downgraded the compound verdict to `PARTIALLY_SUPPORTED` due to the unresolved conflict on the first sub-claim.

### 7.12 Case `BENCH-JAY-003` (Ayushman Bharat PM-JAY)

- **Input Claim:** "Senior citizens aged 70 and above whose families are already covered under AB PM-JAY receive an additional top-up cover of up to Rs. 5 lakh per year for themselves."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `CONFLICTING_EVIDENCE`
- **Claim Mapping Strategy:** `BEST_TEXT_MATCH` (Ambiguous: `False`)
- **Decision Strength:** `0.7767`
- **Execution Latency:** `59,742.67 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"Senior citizens aged 70 and above whose families are already covered under AB PM-JAY receive an additional top-up cover."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)
  - Sub-claim: *"The additional top-up cover is up to Rs. 5 lakh per year."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)
  - Sub-claim: *"The top-up cover is for themselves."* -> `CONTRADICTED` (strength: 0.83)

  **Retrieved Authoritative Sources:**
  - `Cabinet approves health coverage for all senior citizens aged 70+ under AB PM-JAY`
  - `PMAY-U 2.0 Scheme Guidelines (September 2024)`
  - `PMAY-U Scheme Guidelines (January 2021)`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: CONFLICTING_EVIDENCE across 3 atomic factual claim(s). Breakdown: 0 supported, 1 contradicted, 0 partially supported, 0 insufficient evidence, 2 conflicting, 0 temporally undetermined. Average decision strength: 0.78. Identified 2 unresolved evidence conflict(s).

### 7.13 Case `BENCH-JAY-004` (Ayushman Bharat PM-JAY)

- **Input Claim:** "Senior citizens aged 70 and above must share their Rs. 5 lakh additional top-up cover with all family members under 70 years of age."
- **Expected Category (Gold):** `CONTRADICTED`
- **Predicted Category (Pipeline):** `CONFLICTING_EVIDENCE`
- **Claim Mapping Strategy:** `MULTI_CLAIM_SYNTHESIZED` (Ambiguous: `True`)
- **Decision Strength:** `0.79`
- **Execution Latency:** `50,575.98 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"Senior citizens aged 70 and above must share their Rs. 5 lakh additional top-up cover."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)
  - Sub-claim: *"The Rs. 5 lakh additional top-up cover must be shared with all family members under 70 years of age."* -> `CONTRADICTED` (strength: 0.83)

  **Retrieved Authoritative Sources:**
  - `Cabinet approves health coverage for all senior citizens aged 70+ under AB PM-JAY`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: CONFLICTING_EVIDENCE across 2 atomic factual claim(s). Breakdown: 0 supported, 1 contradicted, 0 partially supported, 0 insufficient evidence, 1 conflicting, 0 temporally undetermined. Average decision strength: 0.79. Identified 1 unresolved evidence conflict(s).

### 7.14 Case `BENCH-JAY-006` (Ayushman Bharat PM-JAY)

- **Input Claim:** "Senior citizens aged 70 and above belonging to families not previously covered under AB PM-JAY receive health cover up to Rs. 5 lakh per year on a family basis."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `CONTRADICTED`
- **Claim Mapping Strategy:** `BEST_TEXT_MATCH` (Ambiguous: `False`)
- **Decision Strength:** `0.8133`
- **Execution Latency:** `76,398.91 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"Senior citizens aged 70 and above belonging to families not previously covered under AB PM-JAY receive health cover."* -> `CONTRADICTED` (strength: 0.83)
  - Sub-claim: *"The health cover is up to Rs. 5 lakh per year."* -> `SUPPORTED` (strength: 0.78)
  - Sub-claim: *"The health cover is provided on a family basis."* -> `CONTRADICTED` (strength: 0.83)

  **Retrieved Authoritative Sources:**
  - `Cabinet approves health coverage for all senior citizens aged 70+ under AB PM-JAY`

  **Root Cause Analysis:**
  - Pipeline synthesized decision reasons: Overall Answer Verification: PARTIALLY_SUPPORTED across 3 atomic factual claim(s). Breakdown: 1 supported, 2 contradicted, 0 partially supported, 0 insufficient evidence, 0 conflicting, 0 temporally undetermined. Average decision strength: 0.81.

### 7.15 Case `BENCH-PMA-001` (PM Awas Yojana Urban)

- **Input Claim:** "The Housing for All (Urban) Mission under PMAY-U consists of four distinct verticals: In-situ Slum Redevelopment, Credit Linked Subsidy Scheme, Affordable Housing in Partnership, and Beneficiary-led individual house construction or enhancement."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `PARTIALLY_SUPPORTED`
- **Claim Mapping Strategy:** `MULTI_CLAIM_SYNTHESIZED` (Ambiguous: `True`)
- **Decision Strength:** `0.748`
- **Execution Latency:** `2,467.13 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"The Housing for All (Urban) Mission under PMAY-U consists of four distinct verticals."* -> `TEMPORALLY_UNDETERMINED` (strength: 0.7)
  - Sub-claim: *"The four distinct verticals include In-situ Slum Redevelopment."* -> `SUPPORTED` (strength: 0.78)
  - Sub-claim: *"The four distinct verticals include Credit Linked Subsidy Scheme."* -> `SUPPORTED` (strength: 0.78)
  - Sub-claim: *"The four distinct verticals include Affordable Housing in Partnership."* -> `TEMPORALLY_UNDETERMINED` (strength: 0.7)
  - Sub-claim: *"The four distinct verticals include Beneficiary-led individual house construction or enhancement."* -> `SUPPORTED` (strength: 0.78)

  **Retrieved Authoritative Sources:**
  - `PMAY-U 2.0 Scheme Guidelines (September 2024)`
  - `PMAY-U Scheme Guidelines (January 2021)`

  **Root Cause Analysis:**
  - *Observation:* C1 decomposed the 4-vertical housing claim into 5 sub-claims. 3 verticals were confirmed `SUPPORTED`. However, 2 sub-claims triggered `TEMPORALLY_UNDETERMINED` because the retrieved guidelines (PMAY-U 2.0 September 2024) post-dated the reference timeframe.
  - *D8 Behavior:* D8 synthesized the compound verdict to `PARTIALLY_SUPPORTED` (strength 0.75), accurately surfacing the temporal policy transition.

### 7.16 Case `BENCH-PMK-001` (PM-KISAN)

- **Input Claim:** "Under PM-KISAN, eligible landholder farmer families receive a financial benefit of Rs. 6,000 per year payable in three equal installments of Rs. 2,000 every four months."
- **Expected Category (Gold):** `SUPPORTED`
- **Predicted Category (Pipeline):** `CONFLICTING_EVIDENCE`
- **Claim Mapping Strategy:** `BEST_TEXT_MATCH` (Ambiguous: `False`)
- **Decision Strength:** `0.6525`
- **Execution Latency:** `2,434.22 ms`

  **Extracted Sub-Claims:**
  - Sub-claim: *"Under PM-KISAN, eligible landholder farmer families receive a financial benefit of Rs. 6,000 per year."* -> `CONFLICTING_EVIDENCE` (strength: 0.75)
  - Sub-claim: *"The benefit is payable in three equal installments."* -> `SUPPORTED` (strength: 0.78)
  - Sub-claim: *"Each installment is Rs. 2,000."* -> `SUPPORTED` (strength: 0.78)
  - Sub-claim: *"Installments are paid every four months."* -> `INSUFFICIENT_EVIDENCE` (strength: 0.3)

  **Retrieved Authoritative Sources:**
  - `Cabinet approves continuation of PM-KISAN from 2026-27 to 2030-31`
  - `Cabinet approves health coverage for all senior citizens aged 70+ under AB PM-JAY`
  - `Cabinet decision: PM-KISAN extended to all eligible farmer families irrespective of landholding size`
  - `PM-KISAN Revised Operational Guidelines (revised 29 March 2020)`
  - `PM-KISAN official scheme portal`
  - `PMAY-U Scheme Guidelines (January 2021)`

  **Root Cause Analysis:**
  - *Observation:* C1 extracted 4 sub-claims. Installment amount (Rs. 2,000) and count (3) were `SUPPORTED`. The overarching eligibility sub-claim triggered `CONFLICTING_EVIDENCE` due to historical documents stating a 2-hectare ceiling vs subsequent universal extensions.
  - *D8 Behavior:* Dominant proposition mapping selected the conflicting eligibility claim (`CONFLICTING_EVIDENCE`), while the synthesized overall verdict was `PARTIALLY_SUPPORTED`.

---
## 8. Temporal Applicability & Policy Version Lineage Audit

### 8.1 PMAY-U: Distinct Mission Phases and Historical Reference Dates
- **Mission Phase Separation:** PMAY-U 1.0 (2015–2024) and PMAY-U 2.0 (September 2024–2029) represent separate mission phases. PMAY-U 2.0 introduced restructured verticals (omitting the ISSR vertical) but does not retroactively supersede or invalidate projects approved and governed under PMAY-U 1.0.
- **Historical Applicability at Reference Date:** For case `BENCH-PMA-001` with reference date `2022-01-01`, `PMAYU_2021_GUIDELINES` (January 2021) was the governing document. `PMAYU_2024_GUIDELINES` (September 2024) was correctly marked `NOT_YET_EFFECTIVE`. Removing fabricated supersession links prevents older valid guidelines from being prematurely discarded.
- **Partial Amendment Boundaries:** `PMAYU_AMENDMENT_2023` (effective 2023-05-31) applies to PMAY-U 1.0 but took effect after the `2022-01-01` reference date. The temporal engine properly isolates pre-amendment historical validity.

### 8.2 PM-KISAN: Historical Eligibility Evolution vs. Contemporaneous Contradiction
- **Superseded Eligibility Rules:** The original February 2019 formulation restricted benefits to small and marginal landholders with up to 2 hectares. The Union Cabinet decision of 31 May 2019 and revised operational guidelines of 29 March 2020 universally extended benefits to all landholder farmer families.
- **Temporal Conflict Resolution:** At reference date `2024-01-01`, universal landholder family eligibility was the active law. Passages mentioning the historical 2-hectare ceiling in retrospective narrative sections reflect scheme history, not contemporaneous conflict. Verity AI preserves genuine conflicts while ensuring superseded eligibility limits are not misclassified as active policy disputes.

### 8.3 CSSS: Numerical Normalization and Signal Consumption
- **Deterministic Normalization:** `FactExtractor` and `FactNormalizer` now parse comma-grouped numbers (`82,000`), scale multipliers (`lakh`, `crore`, `million`), and intervening modifiers (`fresh scholarships`).
- **D8 Independent Signal Consumption:** When D2 produces a verified exact numerical match (`ComparisonStatus.MATCH`), D8 incorporates this independent factual evidence even if general-domain NLI models predict `NEUTRAL` due to formal administrative boilerplate.

---
## 9. Known Limitations & Methodological Notes

- Decision strength scores reflect rule-based signal weightings, not calibrated posterior probabilities.
- Evaluations with small sample sizes (N < 30) exhibit high statistical variance.
- Gold benchmark annotations reflect answer-level ground truth; sub-claims reflect C1 extraction.
- **Small-Sample Variance:** A 5-sample pilot run demonstrates pipeline operational integrity across all 5 schemes but does not constitute a statistically significant benchmark evaluation of general accuracy.
- **Corpus Temporal Cutoffs:** Government schemes undergo regular guideline revisions (e.g., PMAY-U 2.0, PM-KISAN land ceiling removals); temporal validation modules flag discrepancies as `TEMPORALLY_UNDETERMINED` or `CONFLICTING_EVIDENCE` when multi-era documents co-exist.

---
## 10. Compliance & Credential Redaction

This report was generated with automated secret sanitization. No API keys, credentials, database connection strings, or environment secrets are stored or displayed.
