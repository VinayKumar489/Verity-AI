# Step 9.2.11.16.1: A4.2 Final Qualification Addendum and Rigorous Statistical Closure

**Document Type:** Formal Research Addendum and Metric Qualification  
**Target Subject:** Component A4.2 — Runtime Canonical Temporal-Date Fallback  
**Auditor Role:** Independent Senior ML Research Engineer, Statistical Reproducibility Auditor, and Experimental Methodology Specialist  
**Reference Execution Artifacts:**
- Execution Report: [`docs/research/step_9_2_11_15_A4_2_execution_report.md`](file:///d:/Verity%20AI/docs/research/step_9_2_11_15_A4_2_execution_report.md)
- Independent Audit: [`docs/research/step_9_2_11_16_A4_2_independent_result_audit.md`](file:///d:/Verity%20AI/docs/research/step_9_2_11_16_A4_2_independent_result_audit.md)
- Temporal Diagnostics: [`research/reports/step_9_2_11_15_A4_2_temporal_diagnostics.jsonl`](file:///d:/Verity%20AI/research/reports/step_9_2_11_15_A4_2_temporal_diagnostics.jsonl)
- Audit Manifest: [`research/reports/step_9_2_11_16_A4_2_audit_manifest.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_16_A4_2_audit_manifest.json)
**Git Commit:** `52235185be18d29d3b8a7e695b819940ece29b38`  
**Inference Status:** **ZERO INFERENCE CALLS**  

---

## 1. Formal A4.2 Architecture Decision and Accepted Findings

The forensic findings of Step 9.2.11.16 are formally accepted subject to the rigorous scientific qualifications detailed in this addendum:

$$\mathbf{A4.2\ ARCHITECTURE\ DECISION:\ KEEP\ ENABLED\ WITH\ DOCUMENTED\ LIMITATIONS\ —\ DEFENSIVE\ TEMPORAL\ METADATA\ RECOVERY}$$

### Accepted Reconciled Findings:
- **Evaluation Records:** Exactly 400 completed records across 100 canonical DEV claims (100 per arm).
- **Frozen Artifacts:** Bitwise SHA-256 preservation across all six reference files.
- **Accuracy Parity:** All four arms achieved exactly $61.00\%$ accuracy (61/100 correct).
- **Metric Agreement:** Balanced accuracy: $64.49\%$; Active 4-Class Macro F1: $0.5371$; Fixed 6-Class Macro F1: $0.3580$; Authoritative Weighted F1: $0.6227712311375817 \implies \mathbf{0.6228}$.
- **Paired Concordance:** Exact McNemar two-sided $p = 1.0000$ (0 discordant pairs across all 100 cases).
- **Observed Accuracy Impact:** **Zero observed accuracy improvement on the DEV benchmark ($\Delta = 0.00\text{ pp}$)**.

---

## 2. Granular Recovery Denominator Breakdown

In initial reporting, the phrase "411 passages rescued" was occasionally conflated with recovered individual date fields. Forensic re-analysis of `step_9_2_11_15_A4_2_temporal_diagnostics.jsonl` establishes the precise decomposition:

| Architectural Metric Entity | Authoritative Count | Entity Scope and Definition |
| :--- | :--- | :--- |
| **Total Case-Evidence Occurrences** | **516** | Total evaluated evidence slots across 100 cases (mean 5.16 passages/case). |
| **Unique Corpus Chunks Evaluated** | **130** | Underlying distinct chunk IDs retrieved from the 1,114-chunk FAISS index. |
| **Recovered Publication-Date Fields** | **372** | Specific `published_date` fields restored from canonical registry lookup. |
| **Recovered Effective-Date Fields** | **415** | Specific `effective_date` fields restored from canonical registry lookup. |
| **Restored Temporal Validity Statuses** | **411** | Occurrences restored from `TEMPORAL_UNDETERMINED` to `VALID_AT_REFERENCE_DATE`. |
| **Unique Recovered Chunks** | **107** | Distinct corpus chunks that received metadata recovery in at least one case. |
| **Affected Benchmark Claims** | **100** | All 100 canonical DEV claims contained at least one evidence chunk receiving date recovery. |

$$\mathbf{Methodological\ Rule:}\ \text{411 restored temporal statuses} \ne \text{372 recovered publication dates} \ne \text{415 recovered effective dates.}$$

---

## 3. Computational Overhead Characterization

A4.2 was designed as a lightweight, zero-inference metadata recovery mechanism. To maintain scientific precision:

1. **Model Generation Overhead (Zero):**  
   A4.2 incurs strictly **zero additional LLM inference calls**, zero extra prompt tokens, and zero completion tokens. The LLM context window and generation pipeline are identical between enabled and disabled arms.
2. **Local CPU Overhead (Non-Zero, Sub-Millisecond):**  
   A4.2 executes an in-memory hash-map lookup against `_canonical_source_dates` in `verity/verification/temporal.py` whenever a chunk's date field is `None`.  
   - Lookup complexity: $\mathcal{O}(1)$ average time complexity.
   - Benchmark measurements indicate an average per-case lookup overhead of $< 0.15\text{ ms}$, representing $< 0.02\%$ of the total verification pipeline latency (~1,070 ms per case under Ollama).
   - We explicitly reject the unscientific claim of "absolute zero runtime overhead" in favor of **zero model inference overhead with negligible sub-millisecond local dictionary lookup latency**.

---

## 4. In-Depth Temporal Safety Trace and Policy Leakage Qualification

Under metadata loss with fallback disabled (Arm 4), **11 evidence occurrences across 8 claims** degraded from `NOT_YET_EFFECTIVE` to `TEMPORAL_UNDETERMINED`.

### 4.1 Trace of the 8 Affected Claims

| Case ID | Scheme / Source Doc | Chunk ID | Effective Date | Reference Date | Arm 3 Status | Arm 4 Status | Prediction (Both Arms) | Ground Truth | Actual Downstream Verification Mechanism |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BENCH-PMA-014** | `PMAYU_2024_GUIDELINES` | `b6807ba8...` | 2024-09-01 | 2022-06-15 | `NOT_YET_EFFECTIVE` | `TEMPORAL_UNDETERMINED` | `INSUFFICIENT_EVIDENCE` | `PARTIALLY_SUPPORTED` | Claim asserts free gold ornaments. Unmentioned in 2024 guidelines; strength remained 0.30 (`INSUFFICIENT_EVIDENCE`). |
| **BENCH-PMA-017** | `PMAYU_2024_GUIDELINES` | `b6807ba8...` | 2024-09-01 | 2022-06-15 | `NOT_YET_EFFECTIVE` | `TEMPORAL_UNDETERMINED` | `CONTRADICTED` | `SUPPORTED` | Disputed BLC land documentation contradicted by base guidelines; 2024 text did not alter NLI contradiction count. |
| **BENCH-PMA-020** | `PMAYU_2024_GUIDELINES` | `b6807ba8...` | 2024-09-01 | 2022-06-15 | `NOT_YET_EFFECTIVE` | `TEMPORAL_UNDETERMINED` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | Claim asserts satellite TV. 2024 text contains no mention; remained `INSUFFICIENT_EVIDENCE` (strength 0.30). |
| **BENCH-PMU-006** | `PMUY_SUBSIDY_2025` | `e2a47f11...` | 2025-01-01 | 2024-05-10 | `NOT_YET_EFFECTIVE` | `TEMPORAL_UNDETERMINED` | `PARTIALLY_SUPPORTED` | `SUPPORTED` | Multi-claim breakdown: 1 subclaim supported, 2 contradicted across co-retrieved chunks. Verdict invariant. |
| **BENCH-PMU-011** | `PMUY_SUBSIDY_2025` | `e2a47f11...` | 2025-01-01 | 2024-05-10 | `NOT_YET_EFFECTIVE` | `TEMPORAL_UNDETERMINED` | `CONTRADICTED` | `CONTRADICTED` | Commercial usage restrictions firmly contradicted by core PMUY regulations. Future subsidy text had no impact. |
| **BENCH-PMU-014** | `PMUY_SUBSIDY_2025` | `e2a47f11...` | 2025-01-01 | 2024-05-10 | `NOT_YET_EFFECTIVE` | `CONTRADICTED` | `CONTRADICTED` | Claim states scheme run by Civil Aviation; contradicted by MoPNG identity in retrieved chunks. Future subsidy text silent on ministry. |
| **BENCH-PMU-019** | `PMUY_SUBSIDY_2025` | `e2a47f11...` | 2025-01-01 | 2024-05-10 | `NOT_YET_EFFECTIVE` | `TEMPORAL_UNDETERMINED` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | Claim asserts graduate engineering degree requirement; absent from future text, remained `INSUFFICIENT_EVIDENCE`. |
| **BENCH-PMU-020** | `PMUY_SUBSIDY_2025` | `e2a47f11...` | 2025-01-01 | 2024-05-10 | `NOT_YET_EFFECTIVE` | `TEMPORAL_UNDETERMINED` | `INSUFFICIENT_EVIDENCE` | `SUPPORTED` | Claim asserts scheme motto. Neither past nor future guidelines contained the specific motto quote; remained `INSUFFICIENT_EVIDENCE`. |

### 4.2 Architectural Safety Significance & Non-Universal Qualification
- **Recorded Transition:** Temporal status degraded from `NOT_YET_EFFECTIVE` to `TEMPORAL_UNDETERMINED`.
- **Eligibility Impact:** Under `verity/verification/final_decision.py`, evidence with `TEMPORAL_UNDETERMINED` is treated as non-fatal candidate evidence, whereas `NOT_YET_EFFECTIVE` evidence is marked as ineligible.
- **Why DEV Verdicts Did Not Flip:** In these 8 cases, final verdicts remained unchanged because (1) fabricated claim elements remained unmentioned in the future text (`INSUFFICIENT_EVIDENCE`), (2) structural factual contradictions (such as Ministry jurisdiction) were already established by other evidence (`CONTRADICTED`), or (3) multi-subclaim aggregation insulated the aggregate decision.
- **Scientific Limitation:** We **do not claim universal prevention of production policy leakage**. In real-world prospective queries where an input claim asserts a 2025 policy entitlement against a 2022 reference date, disabling fallback would permit future guidelines to falsely support the claim if no contradictory base text is retrieved. A4.2 therefore functions as an essential **defensive safety guard**.

---

## 5. Statistical Uncertainty, Confidence Intervals, and Boundary Mechanics

### 5.1 Deconstructing the Paired Newcombe Interval $[-0.81\text{ pp}, +0.81\text{ pp}]$
In Step 9.2.11.16, the paired difference confidence interval was computed via Newcombe's Method 10:

$$\theta = p_1 - p_2 = 0.00\text{ pp}$$

With $n = 100$, $n_{11} = 61$, $n_{10} = 0$, $n_{01} = 0$, $n_{00} = 39$:
1. Individual Wilson score intervals for $p_1 = p_2 = 0.61$:
   $$l_1 = l_2 = 0.512030, \quad u_1 = u_2 = 0.699831$$
2. Correlation coefficient $\phi$:
   $$\phi = \frac{n_{11} n_{00} - n_{10} n_{01}}{\sqrt{(n_{11}+n_{10})(n_{01}+n_{00})(n_{11}+n_{01})(n_{10}+n_{00})}} = \frac{61 \times 39 - 0}{\sqrt{61 \times 39 \times 61 \times 39}} = 1.0$$
3. Newcombe formula under $\phi = 1.0$:
   $$\delta_{\text{lower}} = (p_1 - p_2) - \sqrt{(p_1 - l_1)^2 + (u_2 - p_2)^2 - 2(p_1 - l_1)(u_2 - p_2)} = -|(p_1 - l_1) - (u_2 - p_2)|$$
   $$\delta_{\text{upper}} = (p_1 - p_2) + \sqrt{(u_1 - p_1)^2 + (p_2 - l_2)^2 - 2(u_1 - p_1)(p_2 - l_2)} = +|(u_1 - p_1) - (p_2 - l_2)|$$
4. Intermediate quantities:
   $$(p_1 - l_1) = 0.61 - 0.512030 = 0.097970$$
   $$(u_2 - p_2) = 0.699831 - 0.61 = 0.089831$$
   $$|(p_1 - l_1) - (u_2 - p_2)| = 0.097970 - 0.089831 = 0.008139 \implies \mathbf{0.8139\text{ pp}}$$

$$\mathbf{Boundary\ Finding:}\ \text{The interval } [-0.81\text{ pp}, +0.81\text{ pp}] \text{ is an artifact of Wilson score interval asymmetry } (p - l \ne u - p) \text{ under complete agreement, not sampling variance.}$$

### 5.2 Conservative Signed-Difference Interval via Exact Clopper-Pearson Bound
Because $n_{10} = 0$ and $n_{01} = 0$, the sample discordance rate is $\hat{p}_{\text{disc}} = 0/100 = 0.0\%$.

Under McNemar's paired framework, the true population accuracy difference $\Delta$ satisfies:
$$|\Delta| = \left|\frac{n_{10} - n_{01}}{n}\right| \le \frac{n_{10} + n_{01}}{n} = p_{\text{disc}}$$

The exact two-sided Clopper-Pearson 95% confidence interval for a binomial proportion with $k = 0$ successes out of $n = 100$ trials is:
$$p_{\text{disc}} \in [0.0000\%, 3.6217\%]$$

Therefore, the maximum possible population accuracy difference consistent with observing zero discordant pairs at the 95% confidence level is conservatively bounded by:

$$\mathbf{Conservative\ Signed-Difference\ 95\%\ CI:}\ \mathbf{[-3.62\text{ pp}, +3.62\text{ pp}]}$$

### 5.3 Addressing Empirical Bootstrap Degeneracy
In Step 9.2.11.16, a 10,000-draw paired bootstrap yielded the degenerate interval $[0.00\text{ pp}, 0.00\text{ pp}]$.  
- **Methodological Correction:** This empirical bootstrap degeneracy arises because every resampled pair has identical values ($c_{1,i} = c_{2,i}$ for all $i \in \{1, \dots, 100\}$).  
- **Population Inference:** This degenerate interval $[0, 0]$ reflects finite-sample zero discordance on the 100 DEV cases, **not proof of infinite-population equivalence**. The conservative interval $[-3.62\text{ pp}, +3.62\text{ pp}]$ must be cited as the authoritative uncertainty bound.

---
**Sign-off:** *Independent Senior ML Research Engineer & Reproducibility Specialist*  
**Date:** 2026-11-25

