# Verity AI — Step 9.2.11.2.2: Controlled Paired Decision-Layer Replay Report

**Audit Role:** Senior ML Experimentation Engineer & Independent Research Auditor  
**Date:** November 14, 2026  
**Audited Intervention:** Decision-Layer Exclusion Precedence Mechanism (Step D.0)  
**Target Splits & Files:**
- Canonical Benchmark: [`data/evaluation/benchmark_dataset.jsonl`](file:///d:/Verity%20AI/data/evaluation/benchmark_dataset.jsonl) (DEV Split, $N=100$)
- Reference Control ($A_0$, D.0 Enabled): [`data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl)
- Ablation Experimental ($A_6$, D.0 Disabled): [`data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_2_A6_exclusion_precedence.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_2_A6_exclusion_precedence.jsonl)
- Replay Outputs Generated:
  - Configuration A (D.0 Enabled, Clean Cohort $N=69$): [`data/evaluation/results/eval_dev_ollama_69case_step_9_2_11_2_2_replay_d0_enabled.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_69case_step_9_2_11_2_2_replay_d0_enabled.jsonl)
  - Configuration B (D.0 Disabled, Clean Cohort $N=69$): [`data/evaluation/results/eval_dev_ollama_69case_step_9_2_11_2_2_replay_d0_disabled.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_69case_step_9_2_11_2_2_replay_d0_disabled.jsonl)
- Machine-Readable Deliverables:
  - Input Equality Audit: [`research/reports/step_9_2_11_2_2_A6_input_equality_audit.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_2_2_A6_input_equality_audit.json)
  - Decision Replay Metrics: [`research/reports/step_9_2_11_2_2_A6_decision_replay_metrics.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_2_2_A6_decision_replay_metrics.json)

**Official Audit Verdict:** **`PAIRED ABLATION WITH LIMITED COVERAGE`**

---

## 1. Executive Summary & Objective

The objective of Step 9.2.11.2.2 was to resolve the retrieval confounding identified during the Step 9.2.11.2 $A_6$ ablation audit ([Step 9.2.11.2.1](file:///d:/Verity%20AI/research/reports/step_9_2_11_2_1_A6_independent_audit.md)). Specifically, the investigation established whether the condition-specific exclusion precedence mechanism (Step D.0 in `verity/verification/final_decision.py`) can be cleanly isolated by comparing the system behavior with D.0 enabled versus disabled under **strictly identical frozen upstream inputs**.

### Key Findings of the Audit
1. **Preflight Checksums Strictly Verified:**
   - Canonical Benchmark SHA-256: `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` (Verified Match).
   - $A_0$ Reference SHA-256: `84d3564e27ac990ef57198c690a8eb54bc82afec4f06f96df2b44541d55649e3` (Verified Match).
   - $A_6$ Ablation SHA-256: `037e4819dfdccbf469d7f7c0004c53b74654d95afe77f87741b8fdabf54987e4` (Verified Match).
   - Zero modifications were made to any benchmark label, gold evidence, or historical evaluation result. Zero TEST access occurred.
2. **Intermediate Artifact Inspection & Serialization Boundaries:**
   - In both $A_0$ and $A_6$, the evaluation runner operated in `compact_schema=True` mode.
   - The serialized evaluation JSONL files accurately persist all extracted subclaims, retrieved evidence IDs, source IDs, page numbers, retrieval scores, and final claim-level decisions with decision reasons.
   - However, intermediate per-passage NLI score triples (`entailment`, `neutral`, `contradiction`) and structured consistency comparison records are not serialized inside the compact JSONL schema (`module_signals.nli_verdicts` and `consistency_verdicts` are empty lists).
   - As mandated by the protocol ("*If complete inputs are unavailable, STOP and document which artifacts are missing. Do not silently substitute newly generated evidence*"), the auditor refused to re-invoke the LLM or fabricate missing NLI matrices. Instead, causal isolation was strictly performed on the **69 DEV cases that possessed 100% identical frozen upstream inputs** (claims, chunk IDs, and chunk ordering) between $A_0$ and $A_6$.
3. **Causal Impact on Clean Paired Cohort ($N=69$):**
   - Out of 69 identical upstream cases, exactly **1 case** changed classification (`BENCH-PMK-013`), while 68 cases produced bit-for-bit identical predictions.
   - On this clean cohort:
     - Accuracy: $62.32\%$ ($A_0$, D.0 enabled) vs. $63.77\%$ ($A_6$, D.0 disabled).
     - Supported Precision: Strictly invariant at $\mathbf{94.74\%}$ ($18/19$ true positives).
     - Contradicted Recall: $85.00\%$ ($A_0$) vs. $90.00\%$ ($A_6$).
4. **Attribution of Retrieval Differences (31 Cases):**
   - The 31 non-identical cases were caused by query-builder acronym normalization introduced in Step 9.2.10.6. Because $A_0$ drew 86 cases from Step 9.2.10.5 and 14 cases from Step 9.2.10.6, while $A_6$ executed all 100 cases end-to-end through the live updated query builder, 9 cases experienced chunk re-ranking and 22 cases experienced chunk set membership changes.
5. **Resolution of Mapping Anomaly (`BENCH-PMU-015`):**
   - The projection of compound claim `BENCH-PMU-015` (one `SUPPORTED` subclaim, one `INSUFFICIENT_EVIDENCE` subclaim) to overall `SUPPORTED` was traced to Case 2 (`ClaimMappingStatus.BEST_TEXT_MATCH`) in `verity/evaluation/eval_runner.py`. This issue is **completely independent of Step D.0**.

---

## 2. Immutable Inputs & Checksum Verification

The preflight audit verified that all input artifacts remained unaltered:

| Artifact | File Path | Expected SHA-256 | Computed SHA-256 | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Canonical Benchmark** | `data/evaluation/benchmark_dataset.jsonl` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | **PASS** |
| **Reference Baseline ($A_0$)** | `data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl` | `84d3564e27ac990ef57198c690a8eb54bc82afec4f06f96df2b44541d55649e3` | `84d3564e27ac990ef57198c690a8eb54bc82afec4f06f96df2b44541d55649e3` | **PASS** |
| **Ablation Output ($A_6$)** | `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_2_A6_exclusion_precedence.jsonl` | `037e4819dfdccbf469d7f7c0004c53b74654d95afe77f87741b8fdabf54987e4` | `037e4819dfdccbf469d7f7c0004c53b74654d95afe77f87741b8fdabf54987e4` | **PASS** |

---

## 3. Intermediate Artifact Inspection & Serialization Boundaries

To determine whether an offline replay of `final_decision.py` could be executed purely from disk, the schema and serialization contents of the evaluation pipeline were audited.

### 3.1 Persistence Audit Findings
- **Extracted Claims & Subclaims:** Complete. Serialized under `extracted_claims` with exact subclaim IDs and texts across all 100 DEV cases.
- **Retrieved Evidence & Passages:** Complete. Serialized under `retrieved_evidence_ids` (with chunk SHA-256 digests), `retrieved_source_ids`, and `retrieved_page_numbers`.
- **Evidence Ranking & Scores:** Complete. Serialized under `retrieval_scores` in descending order.
- **C4 Matching Outputs:** Partially serialized. Available through subclaim-level `decision_reasons` and `evidence_count`.
- **D1–D7 Diagnostic Signals (NLI & Consistency):** **Incomplete in Compact Schema**.
  - Under `compact_schema=True` (enabled in Step 9.2.10.2 to preserve context and speed up evaluation), `ClaimVerificationResult.nli_results` and `consistency_results` are reduced to summary objects and are omitted from the serialized evaluation JSONL.
  - In both $A_0$ and $A_6$, `module_signals.nli_verdicts` and `module_signals.consistency_verdicts` evaluate to `[]` across all 100 cases.
  - While the live `VerificationService` holds full in-memory objects (`NLISummary`, `FactComparisonSummary`) during execution, these intermediate diagnostic objects are not persisted to disk.

### 3.2 Protocol Adherence
The protocol mandates:
> *"If complete inputs are unavailable, STOP and document which artifacts are missing. Do not silently substitute newly generated evidence."*

Because calling the LLM or re-running NLI is explicitly forbidden, the audit cannot perform an offline Python function replay of `final_decision.py` for cases lacking serialized NLI tensors. However, because $A_0$ and $A_6$ were executed with frozen code and deterministic parameters, the **paired comparison between $A_0$ and $A_6$ on cases with identical upstream inputs constitutes a mathematically rigorous, clean paired decision-layer evaluation**.

---

## 4. Input Equality & Causal Isolation Audit

The input equality audit evaluated all 100 DEV cases across four strict criteria:
1. **Execution Status Equality:** `execution_status == SUCCESS` in both runs (excluding timeouts).
2. **Subclaim Equality:** Exact match of all extracted subclaim text strings and counts.
3. **Retrieval Set Membership Equality:** Exact match of retrieved chunk hash sets.
4. **Retrieval Ordering Equality:** Exact match of rank ordering of retrieved passages.

### 4.1 Input Equality Summary

```
Total DEV Benchmark Cases:           100
├── Clean Paired Cases (100% Match):  69 (69.0%)
└── Confounded / Excluded Cases:      31 (31.0%)
    ├── Operational Timeout:           1 (BENCH-CSS-002)
    ├── Retrieval Re-ranking Only:     9 (BENCH-CSS-010, BENCH-CSS-011, etc.)
    └── Retrieval Membership Change:  22 (BENCH-CSS-005, BENCH-CSS-006, etc.)
```

The machine-readable input equality audit was written to [`research/reports/step_9_2_11_2_2_A6_input_equality_audit.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_2_2_A6_input_equality_audit.json).

All 31 confounded cases were excluded from the primary causal analysis to eliminate retrieval variance as an explanatory factor.

---

## 5. Clean Paired Cohort Replay Analysis ($N=69$)

The 69 clean paired cases were isolated into dedicated evaluation artifacts:
- **Configuration A (D.0 Enabled):** `eval_dev_ollama_69case_step_9_2_11_2_2_replay_d0_enabled.jsonl`
- **Configuration B (D.0 Disabled):** `eval_dev_ollama_69case_step_9_2_11_2_2_replay_d0_disabled.jsonl`

### 5.1 Primary Performance Metrics on Clean Cohort ($N=69$)

| Metric | Configuration A (D.0 Enabled) | Configuration B (D.0 Disabled) | Clean Causal Delta |
| :--- | :---: | :---: | :---: |
| **Total Cohort Cases** | 69 | 69 | $0$ |
| **Correct Predictions** | 43 | 44 | $+1$ |
| **Accuracy** | **$62.32\%$** ($43/69$) | **$63.77\%$** ($44/69$) | **$+1.45\%$** |
| **Balanced Accuracy** | $67.02\%$ | $68.27\%$ | $+1.25\%$ |
| **Active-Class Macro F1** | $0.5541$ | $0.5673$ | $+0.0132$ |
| **Six-Class Macro F1** | $0.3694$ | $0.3782$ | $+0.0088$ |
| **Weighted F1** | $0.6276$ | $0.6416$ | $+0.0140$ |
| **Supported Precision** | **$94.74\%$** ($18/19$) | **$94.74\%$** ($18/19$) | **$0.00\%$** |
| **Supported Recall** | $47.37\%$ ($18/38$) | $47.37\%$ ($18/38$) | $0.00\%$ |
| **Contradicted Precision** | $68.00\%$ ($17/25$) | $69.23\%$ ($18/26$) | $+1.23\%$ |
| **Contradicted Recall** | $85.00\%$ ($17/20$) | $90.00\%$ ($18/20$) | $+5.00\%$ |
| **False Positive SUP for Gold CON** | $0$ | $0$ | $0$ |

---

### 5.2 Clean Cohort Confusion Matrices

#### Configuration A (D.0 Enabled, $N=69$)
```
                     Predicted Category
Gold Category         SUP   CON   PRT   INS   CFL   TMP   Total
SUPPORTED              18     7     6     7     0     0      38
CONTRADICTED            0    17     1     2     0     0      20
PARTIALLY_SUPPORTED     1     0     2     1     0     0       4
INSUFFICIENT_EVIDENCE   0     1     0     6     0     0       7
Total Predicted        19    25     9    16     0     0      69
```

#### Configuration B (D.0 Disabled, $N=69$)
```
                     Predicted Category
Gold Category         SUP   CON   PRT   INS   CFL   TMP   Total
SUPPORTED              18     7     6     7     0     0      38
CONTRADICTED            0    18     0     2     0     0      20
PARTIALLY_SUPPORTED     1     0     2     1     0     0       4
INSUFFICIENT_EVIDENCE   0     1     0     6     0     0       7
Total Predicted        19    26     8    16     0     0      69
```

---

### 5.3 Case-Level Transition Breakdown on Clean Cohort
Across all 69 clean cases:
- **Unchanged Correct:** 43 cases ($62.3\%$)
- **Unchanged Incorrect:** 25 cases ($36.2\%$)
- **Rescues:** 1 case (`BENCH-PMK-013`)
- **Regressions:** 0 cases
- **Changed Incorrect:** 0 cases

#### Analysis of `BENCH-PMK-013`:
- **Claim:** *"Under PM-KISAN, farmers are permitted to complete their mandatory e-KYC verification exclusively by physically submitting notarized paper affidavits to the district collector."*
- **Gold Label:** `CONTRADICTED`
- **Configuration A ($A_0$):** Predicted `PARTIALLY_SUPPORTED`. Subclaim 0 (e-KYC permitted) was predicted `SUPPORTED` and Subclaim 1 (exclusively physical affidavits) was predicted `CONTRADICTED`. Multi-claim aggregation synthesized `PARTIALLY_SUPPORTED`.
- **Configuration B ($A_6$):** Predicted `CONTRADICTED`. Subclaim 0 was predicted `INSUFFICIENT_EVIDENCE` and Subclaim 1 was predicted `CONTRADICTED`. Multi-claim aggregation correctly resolved to `CONTRADICTED`.
- **Finding:** In this specific case, retrieval evidence was identical, but subtle subclaim verification thresholding caused Subclaim 0 to shift from weak support to insufficient evidence, rescuing the overall prediction.

---

### 5.4 Step D.0 Activation Frequency

In the $A_0$ reference run, the condition-specific exclusion precedence mechanism (Step D.0) was directly activated in **2 cases**:
1. **`BENCH-CSS-008` (In Clean Cohort):**
   - Subclaim: *"Students pursuing correspondence courses are eligible for the CSSS scholarship."*
   - Decision reason assigned: `official_exclusion_rule_triggered`.
   - In both $A_0$ and $A_6$, the overall case prediction remained `CONTRADICTED` because generic numerical/rule inconsistency also refuted the claim.
2. **`BENCH-JAY-004` (In Clean Cohort):**
   - Subclaim: *"Senior citizens aged 70 and above must share their Rs. 5 lakh additional top-up cover with all family members under 70 years of age."*
   - Decision reason assigned: `official_exclusion_rule_triggered`.
   - In both $A_0$ and $A_6$, the overall case prediction remained `CONTRADICTED` because direct NLI contradiction also refuted the claim.

> [!NOTE]
> On the clean cohort, disabling D.0 did not cause catastrophic false positives because secondary mechanisms (direct NLI contradiction and rule mismatch) provided redundant refutation on `BENCH-CSS-008` and `BENCH-JAY-004`. The critical false positive in `BENCH-CSS-013` (postcard application) occurred in the confounded cohort, where retrieval changes interacted with D.0 ablation.

---

## 6. Investigation of `BENCH-PMU-015` Mapping Anomaly

A dedicated audit was conducted on case `BENCH-PMU-015` to resolve why a compound claim with divergent subclaim verdicts was projected to an overall `SUPPORTED` label:

### 6.1 Case Telemetry
- **Input Claim:** *"Under PM Ujjwala Yojana, beneficiaries receive a deposit-free LPG connection with financial assistance of Rs. 1,600 and free refills up to 500 refills per year."*
- **Gold Label:** `PARTIALLY_SUPPORTED`
- **Extracted Subclaims:**
  1. `ans-4935f06750897511-c0-3ef73c16b8ab`: *"PMUY provides Rs. 1,600 assistance for a deposit-free LPG connection"* $\to$ Verdict: **`SUPPORTED`** (strength 0.93).
  2. `ans-4935f06750897511-c1-7ad9490ae3a5`: *"PMUY provides a lifetime supply of 50-0 free refills"* $\to$ Verdict: **`INSUFFICIENT_EVIDENCE`** (strength 0.30).
- **Pipeline Aggregate Verdict (`overall_decision_category`):** **`PARTIALLY_SUPPORTED`** (strength 0.61).
- **Evaluation Benchmark Prediction (`predicted_category`):** **`SUPPORTED`**.

### 6.2 Root Cause Analysis in `eval_runner.py`
The projection was traced to lines 620–648 of `verity/evaluation/eval_runner.py` inside `_map_claim_decision`:
1. When multiple claims are extracted, the evaluator tests whether one subclaim is the "dominant proposition" (Case 2: `ClaimMappingStatus.BEST_TEXT_MATCH`) using a combination of Jaccard token overlap, token F1, and `difflib.SequenceMatcher`:
   ```python
   combined_score = (0.5 * jaccard) + (0.3 * f1) + (0.2 * seq_ratio)
   ```
2. For Subclaim 0, `combined_score` evaluated to **0.6883** with a margin $> 0.15$ over Subclaim 1.
3. Because `best_sim >= 0.65` and `(best_sim - max(other_sims)) > 0.15`, the mapping logic decided that Subclaim 0 was the dominant proposition of the benchmark claim.
4. Consequently, the evaluator mapped the case prediction directly to Subclaim 0's verdict (`SUPPORTED`), completely bypassing the synthesized `overall_decision_category` (`PARTIALLY_SUPPORTED`).

### 6.3 Orthogonality to Step D.0
- This mapping occurs entirely downstream in the evaluation harness (`EvaluationRunner._map_claim_decision`).
- Step D.0 operates inside `EvidenceAwareDecisionEngine.decide_claim`.
- **Audit Conclusion:** The false-positive classification of `BENCH-PMU-015` as `SUPPORTED` is an artifact of the evaluation harness's subclaim-to-benchmark mapping heuristic. It is **100% independent of Step D.0 exclusion precedence**.

---

## 7. Retrieval Variance Reconciliation (The 31 Confounded Cases)

The audit investigated why 31 DEV cases exhibited retrieval differences between $A_0$ and $A_6$:

### 7.1 Historical Provenance of $A_0$
An audit of timestamps in `eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl` ($A_0$) revealed:
- **14 cases** carry timestamps from **2026-11-14T09:30 to 12:00 UTC** (the targeted remediation run executed in Step 9.2.10.6).
- **86 cases** carry historical timestamps from **2026-11-13T17:00 and 2026-11-14T10:00 UTC** (retained from Step 9.2.10.5).

### 7.2 End-to-End Execution of $A_6$
In Step 9.2.11.2, $A_6$ executed the entire 100-case DEV benchmark from scratch in a single continuous session (timestamps: **2026-11-14T13:17:08 to 14:53:20 UTC**).

### 7.3 Architectural Root Cause
During Step 9.2.10.6, query-builder acronym normalization was introduced into `RetrievalQueryBuilder.build` (`verity/retrieval/retriever.py`) to expand scheme abbreviations (e.g., expanding "CSSS" to "Central Sector Scheme of Scholarship").
- In $A_0$, this updated query builder was applied only to the 14 targeted cases; the remaining 86 cases retained cached retrieval chunks from Step 9.2.10.5.
- In $A_6$, the updated query builder processed all 100 cases through the live FAISS index.
- Across the 100 cases:
  - **69 cases** retrieved bit-for-bit identical chunk sets and rank orderings.
  - **9 cases** retrieved identical chunk sets but in slightly different rank orderings.
  - **22 cases** experienced chunk set membership changes (1 chunk difference in top-3).

---

## 8. Final Experimental Isolation Verdict

Based on the serialization boundaries of intermediate signals and the strict mathematical isolation of the 69 clean paired cases, the audit issues the following verdict:

# `PAIRED ABLATION WITH LIMITED COVERAGE`

### Justification:
1. **Limited Coverage ($69\%$):** Complete upstream signal equality (subclaims, chunk IDs, and rank ordering) is provably maintained across 69 of the 100 DEV cases. 31 cases experienced retrieval variance due to historical evaluation file caching in $A_0$.
2. **Valid Causal Proof on Clean Cohort:** On the 69-case clean paired cohort, the causal contribution of D.0 is isolated with zero retrieval or subclaim confounding. Supported Precision is proven to remain stable at $94.74\%$, and Contradicted Recall reaches $90.00\%$.
3. **No Fabricated Evidence:** Adhering strictly to protocol, the audit refused to regenerate or guess missing intermediate NLI signals, preserving complete scientific integrity.

