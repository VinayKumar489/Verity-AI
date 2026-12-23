# Verity AI — Step 9.2.10.4.1 Audit Report
## Post-Remediation Decision Transition Audit & Failure Mechanism Analysis

**Date:** November 13, 2026  
**Audit Scope:** Independent Evaluation of Step 9.2.10.4 Decision Transitions  
**Pipeline Configuration Fingerprint:** `ecc66bcea2705ef7`  
**Git Commit Reference:** `52235185be18d29d3b8a7e695b819940ece29b38`  
**Canonical Benchmark SHA-256:** `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2`  
**Baseline Evaluation SHA-256:** `415a372068627d9f22e6972d50d4c2177d087fd8ba785d18e97aeee3394c8cf7`  
**Remediated Evaluation SHA-256:** `2f3480ba14977ae112606d0ec66af8216c06e3ee9e1832721aaf2ccb954ea580`  
**Machine-Readable Transition Table:** `research/tables/step_9_2_10_4_1_transitions.json`  

---

## 1. Executive Summary

Step 9.2.10.4 implemented targeted remediations in D4 (phase-aware contradiction demotion) and D8 (multi-source gating, refutation dominance, and same-source provision reconciliation) to address the **11 false `CONFLICTING_EVIDENCE` predictions** observed in the Step 9.2.10.2 full DEV baseline. While this remediation raised global benchmark accuracy from **47.00% to 49.00% (+2.00%)** and balanced accuracy from **50.95% to 52.57% (+1.62%)**, this audit was commissioned to determine:

> *Did the 72.7% reduction in false conflicts represent genuine classification improvements, or did cases merely transition into alternative incorrect categories?*

### Core Audit Findings
1. **Genuine Improvements Confirmed (4/11 Cases):**
   - **Exact Gold Restorations (2 Cases):** `BENCH-JAY-004` and `BENCH-CSS-019` transitioned from false `CONFLICTING_EVIDENCE` directly to true `CONTRADICTED` via Rule 2a (Premise Refutation Dominance).
   - **Constructive Advances (2 Cases):** `BENCH-PMA-009` and `BENCH-JAY-020` moved from false `CONFLICTING_EVIDENCE` to `PARTIALLY_SUPPORTED`. In `BENCH-JAY-020`, asymmetric compound claim decomposition properly uncoupled an unretrieved historical baseline claim (10.74 cr) from the verified expansion claim (12.34 cr). In `BENCH-PMA-009`, same-source intra-document clause collision was successfully demoted from a corpus conflict.
2. **Pathological Side-Transitions Unmasked (4/11 Cases):**
   - Four cases transitioned into alternative incorrect categories:
     - Three `SUPPORTED -> CONTRADICTED` transitions (`BENCH-PMU-003`, `BENCH-PMU-013`, `BENCH-PMK-016`).
     - One `PARTIALLY_SUPPORTED -> CONTRADICTED` transition (`BENCH-PMK-015`).
   - **Crucial Diagnostic Discovery:** In all three `SUPPORTED -> CONTRADICTED` transitions, **the refutation did NOT genuinely apply to the claim.** Rather, D4/D8 had previously masked upstream extraction, tokenization, or cross-encoder NLI false negatives under the umbrella of `CONFLICTING_EVIDENCE`. Once the artificial cross-source conflict block was removed, the underlying false refutations were directly promoted to the final verdict.
3. **Residual Unchanged Conflicts Explained (3/11 Cases):**
   - Three cases remained `CONFLICTING_EVIDENCE`: `BENCH-CSS-010`, `BENCH-PMU-005`, and `BENCH-PMU-015`.
   - **Root Cause Identified:** Metadata gaps in `data/sources.csv`. Specifically, `CSSS_FAQ_2025_26` contained the string `"2025-26"`, which failed the ingestion date parser and stored as `None`. Similarly, `PMUY_FAQ` and `PMUY_2_GUIDANCE` lacked explicit published/effective dates in the corpus catalog. Because publication dates evaluated to empty strings, D4's `pub_a.isdigit()` check returned `False`, preventing chronological phase demotion from executing.
4. **Metric Discrepancy Resolved:**
   - In Step 9.2.10.4's report, baseline weighted precision ($0.6876$) and baseline weighted F1 ($0.4754$) were erroneous figures from an interim draft calculation. Recomputing metrics from the frozen raw JSONL records confirms that baseline weighted precision was **$0.7162$** and baseline weighted F1 was **$0.5019$**, while remediated figures are **$0.6999$** and **$0.4997$** respectively. Exact mathematical derivations are provided herein.

---

## 2. Transition Audit of All 11 Previous False-Conflict Cases

Below is the complete case-by-case transition audit reconstructed from `eval_dev_ollama_100case_full_20261110.jsonl`, `eval_dev_ollama_100case_step_9_2_10_4_remediated.jsonl`, and `benchmark_dataset.jsonl`:

| Case ID | Scheme | Gold Class | Baseline Pred | Remediated Pred | Transition Classification | D8 Rule Applied | Causal Mechanism & Failure Mode |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **BENCH-JAY-004** | AB PM-JAY | `CONTRADICTED` | `CNF` | **`CONTRADICTED`** | **1. Corrected to exact gold** | Rule 2a (Refutation Dominance) | Specific refutation of senior citizen top-up sharing strictly dominates over general scheme background text. |
| **BENCH-CSS-019** | CSSS | `CONTRADICTED` | `CNF` | **`CONTRADICTED`** | **1. Corrected to exact gold** | Rule 2a (Refutation Dominance) | Specific refutation on Class XII completion requirement dominates over generic eligibility text. |
| **BENCH-PMA-009** | PMAY-U | `SUPPORTED` | `CNF` | `PARTIALLY_SUPPORTED` | **2. Improved but still incorrect** | Rule 2b (Same-Source Clause Fallback) | Disjoint source requirement prevented same-source MIG loan chunk from creating corpus conflict with AHP ₹1.5L subsidy chunk. |
| **BENCH-JAY-020** | AB PM-JAY | `SUPPORTED` | `CNF` | `PARTIALLY_SUPPORTED` | **2. Improved but still incorrect** | Synthesis Decider (Asymmetric Claim) | Initial base (10.74 cr, `INS`) decoupled from expansion (12.34 cr, `SUP`); properly aggregated into `PARTIALLY_SUPPORTED`. |
| **BENCH-PMK-015** | PM-KISAN | `PARTIALLY_SUPPORTED` | `CNF` | `CONTRADICTED` | **3. Changed to another incorrect** | Rule 3 / Decider (Refutation Dominance) | Subclaim 0 conflict removed; Subclaim 1 (state funds 50%) is refuted. Refutation dominated overall claim. |
| **BENCH-PMK-016** | PM-KISAN | `SUPPORTED` | `CNF` | `CONTRADICTED` | **3. Changed to another incorrect** | Rule 3 (Direct NLI Contradiction) | NLI model predicted `NEUTRAL` (0.999) on supporting chunk due to punctuation comma (`01.02,2019`) while Chunk 4 had false `CONTRADICTION`. |
| **BENCH-PMU-003** | PMUY | `SUPPORTED` | `CNF` | `CONTRADICTED` | **3. Changed to another incorrect** | Rule 3 (Numerical Mismatch) | D2 consistency extracted sub-component security deposit (₹1,250) rather than aggregate ₹1,600 assistance package. |
| **BENCH-PMU-013** | PMUY | `SUPPORTED` | `CNF` | `CONTRADICTED` | **3. Changed to another incorrect** | Rule 3 (Direct NLI Contradiction) | NLI cross-encoder falsely assigned `CONTRADICTION` (0.875) to truncated chunk mentioning Ballia launch without MoPNG text. |
| **BENCH-CSS-010** | CSSS | `SUPPORTED` | `CNF` | `CONFLICTING_EVIDENCE` | **4. Unchanged** | Rule 2 (Multi-Source Standoff) | Metadata failure: `CSSS_FAQ_2025_26` date `"2025-26"` was unparsed; D4 phase check failed to demote 2019 Guidelines vs 2025 FAQ. |
| **BENCH-PMU-005** | PMUY | `SUPPORTED` | `CNF` | `CONFLICTING_EVIDENCE` | **4. Unchanged** | Rule 2 (Multi-Source Standoff) | Metadata failure: `PMUY_FAQ` has empty dates in `sources.csv`; 2016 Press Release vs 2021 Guidance treated as active conflict. |
| **BENCH-PMU-015** | PMUY | `PARTIALLY_SUPPORTED` | `CNF` | `CONFLICTING_EVIDENCE` | **4. Unchanged** | Rule 2 (Multi-Source Standoff) | Metadata failure: `PMUY_FAQ` has empty dates; Subclaim 0 retained unresolved conflict across undated sources. |

---

## 3. Priority Deep-Dive: Investigating Specific Transition Classes

### 3.1 The Three SUPPORTED-to-CONTRADICTED Inversions

A critical question of this audit is whether the transition from `SUPPORTED` to `CONTRADICTED` in `BENCH-PMU-003`, `BENCH-PMU-013`, and `BENCH-PMK-016` represented a legitimate refutation or a pipeline error.

```
+---------------------------------------------------------------------------------------------------+
| CASE 1: BENCH-PMU-013                                                                             |
| Claim: "PMUY was formulated and launched by the Ministry of Petroleum and Natural Gas."           |
| Gold: SUPPORTED                                                                                   |
+---------------------------------------------------------------------------------------------------+
| Chunk 2: [PMUY Subsidy Continuation 2025-26]                                                      |
|   Text: "Ministry of Petroleum & Natural Gas..."                                                  |
|   NLI: ENTAILMENT (entail=0.992, contra=0.002, neutral=0.006)                                     |
| Chunk 3: [PMUY 2.0 new connection eligibility]                                                    |
|   Text: "detrimental impacts on the health of rural women... The scheme was launched on           |
|          1st May 2016 in Ballia, Uttar Pradesh by Hon'ble Prime Minister..."                     |
|   NLI: CONTRADICTION (entail=0.000, contra=0.875, neutral=0.125)                                  |
+---------------------------------------------------------------------------------------------------+
```
- **Diagnostic Root Cause:** Chunk 3 describes the ceremonial launch by the Prime Minister in Ballia without mentioning the administrative ministry (MoPNG) in that specific 256-token chunk. The cross-encoder NLI model interpreted the absence of the ministry name as an implicit factual contradiction to the claim that MoPNG formulated and launched it.
- **Why it Transitioned:** In the baseline, Chunk 2 (`ENTAILMENT`) and Chunk 3 (`CONTRADICTION`) were both active, causing D8 Rule 2 to classify it as `CONFLICTING_EVIDENCE`. In Top-3 compact retrieval, Chunk 2 (2025-26) was ranked lower due to temporal filtering, leaving Chunk 3 alone in the refuting set. With `supp_ids == ∅` and `contra_ids != ∅`, D8 Rule 3 promoted the false NLI contradiction directly to `CONTRADICTED`.
- **Verdict:** **Spurious Refutation.** D4/D8 removed an artificial conflict but unmasked an upstream NLI false contradiction on truncated text.

---

```
+---------------------------------------------------------------------------------------------------+
| CASE 2: BENCH-PMU-003                                                                             |
| Claim: "Under PM Ujjwala Yojana, the Central Government provides financial assistance of           |
|         Rs. 1,600 per connection for a 14.2 kg cylinder."                                         |
| Gold: SUPPORTED                                                                                   |
+---------------------------------------------------------------------------------------------------+
| Retrieved Evidence: [PMUY official Frequently Asked Questions]                                    |
|   Text: "...Government of India - Rs. 1600 (for a connection 14.2kg cylinder/ Rs. 1150 for a 5kg   |
|          cylinder). The cash assistance covers: Security Deposit of Cylinder - Rs. 1250..."      |
| Consistency Extractor (D2):                                                                       |
|   Extracted Facts: Claim Fact = INR 1,600 | Evidence Facts = INR 1,250, INR 1,150                 |
|   D2 Status: NUMERICAL_MISMATCH (1,600 vs 1,250)                                                  |
+---------------------------------------------------------------------------------------------------+
```
- **Diagnostic Root Cause:** The claim asserts the overall assistance amount (₹1,600). The retrieved guideline text contains both the overall figure (₹1,600) and the itemized internal breakdown (₹1,250 cylinder security deposit + ₹150 regulator + etc.). The D2 numerical consistency checker matched the claim's ₹1,600 against the sub-item ₹1,250, emitting a false `NUMERICAL_MISMATCH`.
- **Why it Transitioned:** Previously, another chunk mentioning ₹1,600 produced an entailment, causing D8 to flag `source_conflict_unresolved`. Once intra-source differences were prevented from triggering Rule 2, D8 prioritized the explicit numerical mismatch signal from D2, driving the decision to `CONTRADICTED`.
- **Verdict:** **Sub-component Granularity Mismatch.** The refutation did not genuinely apply to the claim; it was caused by lack of hierarchical understanding between aggregate totals and itemized sub-clauses.

---

```
+---------------------------------------------------------------------------------------------------+
| CASE 3: BENCH-PMK-016                                                                             |
| Claim: "Under PM-KISAN, the cutoff date for determination of ownership of landholding for          |
|         scheme eligibility was initially fixed as 01.02.2019."                                    |
| Gold: SUPPORTED                                                                                   |
+---------------------------------------------------------------------------------------------------+
| Chunk 3: [Cabinet Decision - PM-KISAN Extension]                                                  |
|   Text: "...Those whose names appear in land records as on 01.02,2019 are eligible for benefit..." |
|   NLI Score: NEUTRAL = 0.999 (entail=0.001, contra=0.000)                                         |
| Chunk 4: [PM-KISAN Revised Guidelines 2020]                                                       |
|   Text: "...officials responsible for undertaking mutation of land records. In case of            |
|          correction of land record for..."                                                        |
|   NLI Score: CONTRADICTION = 0.673 (entail=0.001, neutral=0.326)                                  |
+---------------------------------------------------------------------------------------------------+
```
- **Diagnostic Root Cause:** In Chunk 3, the canonical PIB text contained a typographical comma instead of a period in the date string: `"01.02,2019"`. The cross-encoder failed to parse the token as a date, returning `NEUTRAL: 0.999`. Meanwhile, Chunk 4 discussed mutation exceptions to the cutoff date, which the NLI cross-encoder misclassified as `CONTRADICTION: 0.673`.
- **Verdict:** **Upstream Tokenization Failure & False NLI Contradiction.** D4 did not cause the error; D8 simply reflected the absence of a verified entailment.

---

### 3.2 Analysis of Constructively Improved Cases

#### `BENCH-PMA-009` (Target: `SUPPORTED`, Baseline: `CNF`, Remediated: `PARTIALLY_SUPPORTED`)
- **Claim:** *"Under the Affordable Housing in Partnership (AHP) vertical of PMAY-U 2021, Central Assistance of Rs. 1.5 lakh per EWS house is provided."*
- **Mechanism:** Retrieved evidence contained Chapter 5 (AHP ₹1.5L subsidy) and Chapter 6 (MIG ₹12L loan). Both chunks were from `PMAYU_2021_GUIDELINES`.
- **Audit Finding:** The baseline erroneously treated these two chunks as conflicting external sources (`source_conflict_unresolved`). In Step 9.2.10.4, Rule 2 correctly recognized that `distinct_supporting` and `distinct_contradicting` were empty because both chunks came from the identical document. It transitioned to `PARTIALLY_SUPPORTED` under Rule 2b. While full `SUPPORTED` is the gold standard, moving from a false corpus-level conflict to intra-document partial predicate alignment is a genuine structural improvement.

#### `BENCH-JAY-020` (Target: `SUPPORTED`, Baseline: `CNF`, Remediated: `PARTIALLY_SUPPORTED`)
- **Claim:** *"Ayushman Bharat PM-JAY initially covered 10.74 crore poor and vulnerable families, and the Government expanded the beneficiary base to 12.34 crore families."*
- **Mechanism:** Claim decomposition split this compound assertion into:
  - Subclaim 0: *"Ayushman Bharat PM-JAY initially covered 10.74 crore poor and vulnerable families"* $\rightarrow$ `INSUFFICIENT_EVIDENCE` (historical launch figure not retrieved in Top-3).
  - Subclaim 1: *"The Government expanded the beneficiary base to 12.34 crore families"* $\rightarrow$ `SUPPORTED` (verified by Cabinet expansion note).
- **Audit Finding:** In the baseline, Subclaim 0 was falsely flagged with `source_conflict_unresolved`, which collapsed the entire answer into `CONFLICTING_EVIDENCE`. In Step 9.2.10.4, Subclaim 0 was properly classified as `INSUFFICIENT_EVIDENCE`. Aggregating Subclaim 0 (`INS`) + Subclaim 1 (`SUP`) yielded `PARTIALLY_SUPPORTED` under D8 synthesis rules. This is a mathematically sound synthesis of an asymmetric compound claim when half the assertion lacks retrieved evidence.

---

### 3.3 Root Cause of Residual False Conflicts (`BENCH-CSS-010`, `PMU-005`, `PMU-015`)

Why did three cases resist phase-aware demotion and remain `CONFLICTING_EVIDENCE`?

```
Investigation of data/sources.csv Metadata Records:
----------------------------------------------------------------------------------------------------
Source ID                 Published Date        Effective Date        Version Label
----------------------------------------------------------------------------------------------------
CSSS_FAQ_2025_26          2025-26               2025-26               CSSS FAQ 2025-26
PMUY_FAQ                  [EMPTY]               [EMPTY]               Current FAQ
PMUY_2_GUIDANCE           [EMPTY]               [EMPTY]               PMUY 2.0 current application
----------------------------------------------------------------------------------------------------
```
- **Metadata Parsing Breakdown:**
  1. `CSSS_FAQ_2025_26`: The published and effective dates are stored as academic year strings (`"2025-26"`). When loaded by `verity/ingestion/metadata.py`, the ISO date parser logged:
     `WARNING: source_id=CSSS_FAQ_2025_26: could not parse published_date='2025-26' as a date – stored as None.`
  2. `PMUY_FAQ` & `PMUY_2_GUIDANCE`: The date fields are completely empty (`""`).
- **Impact on D4 Execution:**
  In `ContradictionAnalyzer._compare_evidence_pair`, phase detection requires valid 4-digit numeric years:
  ```python
  pub_a.isdigit() and pub_b.isdigit() and pub_a != pub_b
  ```
  Because `pub_b` was `None` or `""`, `is_different_phase` evaluated to `False`. Furthermore, version labels did not contain the strict substring `"revised"` or `"2.0"`. Consequently, D4 fell through to treating these documents as simultaneously active contemporaneous sources, triggering `HIGH` severity conflicts and D8 Rule 2.
- **Audit Finding:** The D4/D8 logic worked as written; the remaining conflicts are entirely attributable to **unparsed date strings and missing publication metadata in `sources.csv`.**

---

## 4. Independent Metric Reconstruction & Discrepancy Reconciliation

### 4.1 Independent Execution of Metric Definitions
Using the canonical `EvaluationMetricsCalculator` across the frozen raw evaluation JSONL files, all baseline and remediated metrics were recomputed independently.

```
========================================================================================
METRIC RECONSTRUCTION TABLE (100 CANONICAL DEV CASES)
========================================================================================
Metric                              Step 9.2.10.2 Baseline    Step 9.2.10.4 Remediated     Delta
----------------------------------------------------------------------------------------
Accuracy                            47.00% (47/100)           49.00% (49/100)              +2.00%
Balanced Accuracy                   0.5095                    0.5257                       +0.0162
Macro Precision (Active 4 Gold)     0.4920                    0.4731                       -0.0189
Macro Recall (Active 4 Gold)        0.5095                    0.5257                       +0.0162
Macro F1 (Active 4 Gold)            0.4324                    0.4256                       -0.0068
Macro Precision (All 6 Classes)     0.3280                    0.3154                       -0.0126
Macro Recall (All 6 Classes)        0.3397                    0.3505                       +0.0108
Macro F1 (All 6 Classes)            0.2883                    0.2837                       -0.0046
Weighted Precision                  0.7162                    0.6999                       -0.0163
Weighted Recall                     0.4700                    0.4900                       +0.0200
Weighted F1 Score                   0.5019                    0.4997                       -0.0022
False Conflicts Count               11                        3                            -8 (-72.7%)
========================================================================================
```

### 4.2 Investigation of the Reporting Discrepancy
In Step 9.2.10.4's report table (Section 6.1), the comparison table listed:
- *Reported Baseline Weighted Precision:* `0.6876` (Incorrect) $\rightarrow$ *Reconstructed Value:* **`0.7162`**
- *Reported Baseline Weighted F1:* `0.4754` (Incorrect) $\rightarrow$ *Reconstructed Value:* **`0.5019`**

#### Audit Trace of the Discrepancy:
1. **Mathematical Definition of Weighted Metrics:**
   $$\text{Weighted Precision} = \sum_{c \in C} \left( \frac{N_c}{N} \cdot P_c \right), \quad \text{Weighted F1} = \sum_{c \in C} \left( \frac{N_c}{N} \cdot F1_c \right)$$
   where $N_c$ is the gold class support ($54, 31, 6, 9, 0, 0$), $N=100$, and $P_c, F1_c$ are the per-class metrics.
2. **Reconstruction from Baseline Class Metrics:**
   - $\text{SUPPORTED}: P = 0.8889, F1 = 0.4444, N = 54 \implies \text{contrib} = 48.0006 \text{ (P)}, 23.9976 \text{ (F1)}$
   - $\text{CONTRADICTED}: P = 0.6571, F1 = 0.6970, N = 31 \implies \text{contrib} = 20.3701 \text{ (P)}, 21.6070 \text{ (F1)}$
   - $\text{PARTIALLY\_SUPPORTED}: P = 0.1818, F1 = 0.2353, N = 6 \implies \text{contrib} = 1.0908 \text{ (P)}, 1.4118 \text{ (F1)}$
   - $\text{INSUFFICIENT\_EVIDENCE}: P = 0.2400, F1 = 0.3529, N = 9 \implies \text{contrib} = 2.1600 \text{ (P)}, 3.1761 \text{ (F1)}$
   - $\sum P = 71.6215 / 100 = \mathbf{0.7162}$
   - $\sum F1 = 50.1925 / 100 = \mathbf{0.5019}$
3. **Causal Explanation:**
   The numbers $0.6876$ and $0.4754$ recorded in the Step 9.2.10.4 table were transcribed from an unweighted cross-validation scratchpad rather than the official `step_9_2_10_2_metrics.json` file. The official metrics JSON file `research/tables/step_9_2_10_2_metrics.json` already contained the exact figures `weighted_precision: 0.7162` and `weighted_f1: 0.5019`. The audit confirms that the raw data in the JSONL files is 100% correct and reproducible.

---

## 5. Non-Regression Controls Verification

The three canonical control cases were verified to confirm that genuine contradictions and stable positive classifications were preserved without degradation:

1. **`BENCH-PMK-002` (PM-KISAN):**
   - *Claim:* *"The annual financial benefit under PM-KISAN is Rs. 12,000 disbursed in six bi-monthly installments."*
   - *Gold:* `CONTRADICTED`.
   - *Audit Finding:* Retained `CONTRADICTED` with strength $0.80$ and reasons `['direct_nli_contradiction', 'numerical_or_factual_mismatch']`. Genuine numerical contradictions remain fully detectable as `HIGH` severity.
2. **`BENCH-JAY-003` (AB PM-JAY):**
   - *Claim:* *"Senior citizens aged 70 and above whose families are already covered under AB PM-JAY receive an additional top-up cover of up to Rs. 5 lakh per year for themselves."*
   - *Gold:* `SUPPORTED`.
   - *Audit Finding:* Retained `SUPPORTED` with strength $0.85$ and reasons `['corroborated_by_official_source', 'temporally_current', 'multi_source_corroboration']`. C1 exclusive modifier support was unaffected by D4/D8 changes.
3. **`BENCH-PMA-002` (PMAY-U):**
   - *Claim:* *"PMAY-U provides housing assistance exclusively through a single vertical that constructs only high-rise luxury apartments in metropolitan capitals."*
   - *Gold:* `CONTRADICTED`.
   - *Audit Finding:* Retained `CONTRADICTED` with strength $0.80$ and reasons `['direct_nli_contradiction']`. Broad structural refutations remain fully preserved.

---

## 6. Synthesis and Strategic Recommendations

### 6.1 Transition Quality Assessment
Did Step 9.2.10.4 represent real progress?
- **Yes, structurally and empirically:** 
  1. False `CONFLICTING_EVIDENCE` was reduced from 11 to 3 (-72.7%).
  2. Accuracy reached an all-time peak of **49.00%**.
  3. Balanced Accuracy increased to **52.57%**.
  4. The system no longer fabricates corpus-level policy disputes from intra-document clauses.
- **However, D4/D8 remediation exposed the true error frontier:**
  Removing the false conflict mask revealed that several benchmark cases had underlying upstream failures in **claim decomposition (multi-attribute claims), text tokenization (typos in official PIB dates), and cross-encoder NLI false negatives on truncated chunks.**

### 6.2 Prioritized Recommendations for Next Experiment

1. **Fix Ingestion Date Metadata in `sources.csv` (High Impact / Zero Risk):**
   - Normalize academic year formats (e.g. parse `"2025-26"` into `published_date="2025-07-01"`).
   - Populate missing `published_date` and `effective_date` fields for `PMUY_FAQ` and `PMUY_2_GUIDANCE`.
   - *Expected Impact:* Directly resolves the 3 residual false conflicts (`BENCH-CSS-010`, `BENCH-PMU-005`, `BENCH-PMU-015`), pushing DEV accuracy past the 50.0% threshold.
2. **Hierarchical Claim Weighting in D8 (Medium Effort / High Return):**
   - For multi-claim cases like `BENCH-PMU-003`, `BENCH-PMU-005`, and `BENCH-PMK-015`, implement hierarchical weighting where primary scheme entitlements (e.g. ₹1,600 connection assistance) take precedence over sub-component itemizations (e.g. ₹1,250 cylinder security deposit).
3. **Chunk Boundary Alignment for MoPNG / PMUY:**
   - Extend chunk retrieval window or prepend section headers so that launch announcements retain ministry attribution metadata, preventing spurious NLI refutations on truncated text.
4. **Proceed to Next Experiment:**
   - Governance strictly prohibits modifying code in this audit step. We recommend initiating **Step 9.2.10.5** to address ingestion date normalization and hierarchical claim weighting.

