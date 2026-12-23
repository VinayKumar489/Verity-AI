# Verity AI — Step 9.2.11.3.5: Arm A Historical-to-Current Reconciliation Audit

**Audit Role:** Independent ML Evaluation Auditor  
**Date:** November 15, 2026  
**Audited Subject:** Reconciliation between Historical $A_0$ (Step 9.2.10.6) and Current-Code Arm A (Step 9.2.11.3.4)  
**Evaluation Partition:** Canonical DEV Dataset ($N = 100$ cases, 100% execution completion in both runs)  
**Deliverable Artifacts:**
- Audit Report: [`research/reports/step_9_2_11_3_5_arm_a_reconciliation_audit.md`](file:///d:/Verity%20AI/research/reports/step_9_2_11_3_5_arm_a_reconciliation_audit.md)
- Audit Metrics JSON: [`research/reports/step_9_2_11_3_5_arm_a_reconciliation_metrics.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_3_5_arm_a_reconciliation_metrics.json)  
  SHA-256: `d84be3320c107bea61bc5a96c4b7b351e61aafd8ef8c2eb3dee98e7b50f3a76d`
- Audit Script: [`scripts/audit_step_9_2_11_3_5.py`](file:///d:/Verity%20AI/scripts/audit_step_9_2_11_3_5.py)  
  SHA-256: `95ed710647a95f9991a19c29b794698ce1608fd6679f1f46c4b8224b90291ab1`

**Official Audit Verdict:** **`VERIFIED WITH LIMITATIONS — DIFFERENCES IDENTIFIED`**

---

## 1. Executive Summary & Objective

The objective of Step 9.2.11.3.5 is to conduct a rigorous forensic audit reconciling the current-code Arm A evaluation output from Step 9.2.11.3.4 against the historical Step 9.2.10.6 $A_0$ reference output. While both evaluation runs report an identical top-level accuracy of **61.00% (61/100)**, identical balanced accuracy of **64.49%**, and identical contradicted recall of **83.87% (26/31)**, case-level reconciliation reveals that the two runs are **not bit-for-bit identical**:
- Exactly **5 cases** shifted final prediction categories.
- Exactly **31 cases** had different retrieved evidence chunk IDs.

This audit establishes the definitive, verified root causes of these differences, proves that the paired $A_1$ temporal retrieval experiment (Step 9.2.11.3.4) remains completely valid, and specifies which artifact must be used as the canonical reference for Verity AI going forward.

---

## 2. Cryptographic Checksum Ledger

All input artifacts were verified prior to analysis:

| Artifact Name | File Path | Expected SHA-256 | Actual SHA-256 | Verification Status |
| :--- | :--- | :--- | :--- | :---: |
| **Canonical Benchmark** | [`data/evaluation/benchmark_dataset.jsonl`](file:///d:/Verity%20AI/data/evaluation/benchmark_dataset.jsonl) | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | **PASS** |
| **Historical $A_0$ (9.2.10.6)** | [`data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl) | `84d3564e27ac990ef57198c690a8eb54bc82afec4f06f96df2b44541d55649e3` | `84d3564e27ac990ef57198c690a8eb54bc82afec4f06f96df2b44541d55649e3` | **PASS** |
| **Current Arm A (9.2.11.3.4)** | [`data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl) | `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b` | `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b` | **PASS** |

No benchmark annotations, labels, or historical files were modified. DEV split only. Zero TEST access occurred.

---

## 3. Metrics Reconciliation & Side-by-Side Comparison

Independent reconstruction of all metrics directly from the raw records against the canonical benchmark labels:

### 3.1 Aggregate Metric Comparison

| Metric | Historical $A_0$ (9.2.10.6) | Current Arm A (9.2.11.3.4) | Delta ($\Delta_{\text{Curr} - \text{Hist}}$) | Reconciliation Finding |
| :--- | :---: | :---: | :---: | :--- |
| **Execution Completion** | **100/100 (100.0%)** | **100/100 (100.0%)** | $0.00$ pp | Identical complete coverage |
| **Accuracy (Completed Denom.)** | **61.00%** (61/100) | **61.00%** (61/100) | $\mathbf{0.00}$ pp | **Strictly Invariant** |
| **Accuracy (Benchmark Denom.)** | **61.00%** (61/100) | **61.00%** (61/100) | $\mathbf{0.00}$ pp | **Strictly Invariant** |
| **Balanced Accuracy** | **64.49%** | **64.49%** | $\mathbf{0.00}$ pp | **Strictly Invariant** |
| **Active-Class Macro Precision** | 54.43% | 53.92% | $-0.51$ pp | Slight precision trade-off |
| **Active-Class Macro Recall** | 64.49% | 64.49% | $0.00$ pp | Strictly Invariant |
| **Active-Class Macro F1** | **0.5338** | **0.5371** | $\mathbf{+0.0033}$ | Micro-gain (+0.33 pp) |
| **All-Class (6-Class) Macro F1** | 0.3559 | 0.3580 | $+0.0021$ | Micro-gain |
| **Weighted F1** | 0.6274 | 0.6228 | $-0.0046$ | Minor support weight shift |
| **Supported Precision** | **96.15%** (25/26) | **92.59%** (25/27) | $-3.56$ pp | 1 extra false positive |
| **Supported Recall** | 46.30% (25/54) | 46.30% (25/54) | $0.00$ pp | Strictly Invariant |
| **Contradicted Precision** | 66.67% (26/39) | 65.00% (26/40) | $-1.67$ pp | Minor precision shift |
| **Contradicted Recall** | **83.87%** (26/31) | **83.87%** (26/31) | $\mathbf{0.00}$ pp | **Strictly Invariant** |
| **FP Supported on Contradicted** | 0/31 (0.00%) | 1/31 (3.23%) | $+3.23$ pp | 1 case (`BENCH-CSS-013`) |

### 3.2 Side-by-Side Confusion Matrices
*Rows: Ground Truth Expected Category | Columns: System Predicted Category*

```
                           HISTORICAL A0 (Step 9.2.10.6)
Gold \ Predicted           SUPPORT   CONTRAD   PARTIAL   INSUFFI   Total
-------------------------------------------------------------------------
SUPPORTED                       25        10         7        12      54
CONTRADICTED                     0        26         3         2      31
PARTIALLY_SUPPORTED              1         1         3         1       6
INSUFFICIENT_EVIDENCE            0         2         0         7       9
-------------------------------------------------------------------------
Total Predicted                 26        39        13        22     100

                           CURRENT ARM A (Step 9.2.11.3.4)
Gold \ Predicted           SUPPORT   CONTRAD   PARTIAL   INSUFFI   Total
-------------------------------------------------------------------------
SUPPORTED                       25        11         8        10      54
CONTRADICTED                     1        26         2         2      31
PARTIALLY_SUPPORTED              1         1         3         1       6
INSUFFICIENT_EVIDENCE            0         2         0         7       9
-------------------------------------------------------------------------
Total Predicted                 27        40        13        20     100
```

Notice that for `PARTIALLY_SUPPORTED` ($N=6$) and `INSUFFICIENT_EVIDENCE` ($N=9$), the confusion matrix sub-blocks are **100% identical**. All shifts are confined to the interaction between `SUPPORTED` and `CONTRADICTED` gold cohorts.

---

## 4. Paired Case-Level Reconciliation ($2 \times 2$)

Comparing the 100 cases side by side between Historical $A_0$ and Current Arm A:

```
                                  Current Arm A (Step 9.2.11.3.4)
                                  Correct (61)   Incorrect (39)
Historical A0 (Step 9.2.10.6)
   Correct (61)                       59 (a)           2 (b)       | 61
 Incorrect (39)                        2 (c)          37 (d)       | 39
                                      ------          ------
                                        61              39         | 100
```

- **$a = 59$:** Both runs correctly predicted the gold label.
- **$b = 2$:** Correct in Historical $A_0$, but incorrect in Current Arm A (`BENCH-CSS-010`, `BENCH-CSS-013`).
- **$c = 2$:** Incorrect in Historical $A_0$, but correct in Current Arm A (`BENCH-CSS-017`, `BENCH-PMK-013`).
- **$d = 37$:** Both runs were incorrect (with 1 case shifting category: `BENCH-PMA-017`).
- **Concordant Predictions:** Exactly **95 / 100 cases (95.0%)** produced identical predictions.
- **Discordant Predictions:** Exactly **5 / 100 cases (5.0%)** changed predictions.
- Because $b = c = 2$, the net accuracy difference is exactly $\mathbf{0.00\text{ percentage points}}$.

---

## 5. Forensic Audit of the 5 Changed Predictions

```
                                [PREDICTION TRANSITION MAP]
 Case ID        Scheme    Gold Label      Historical A0        Current Arm A        Retrieval Equal?  Net Correctness
--------------------------------------------------------------------------------------------------------------------
BENCH-CSS-010   CSSS      SUPPORTED       SUPPORTED (✓)        PARTIALLY_SUPP (✗)   False             $-1$ (Loss)
BENCH-CSS-013   CSSS      CONTRADICTED    CONTRADICTED (✓)     SUPPORTED (✗)        False             $-1$ (Loss)
BENCH-CSS-017   CSSS      SUPPORTED       INSUFFICIENT_EVID(✗) SUPPORTED (✓)        False             $+1$ (Gain)
BENCH-PMA-017   PMAY-U    SUPPORTED       INSUFFICIENT_EVID(✗) CONTRADICTED (✗)     False              $0$ (Neutral)
BENCH-PMK-013   PM-KISAN  CONTRADICTED    PARTIALLY_SUPP (✗)   CONTRADICTED (✓)     True              $+1$ (Gain)
```

### 5.1 Case-by-Case Deep Dive

#### 1. BENCH-CSS-010 (CSSS, Gold: SUPPORTED) — Loss
- **Claim:** Quota distributed between Science, Commerce, and Humanities in ratio 3:2:1 within each State Board.
- **Historical A0:** Retrieved `[8ca0993a, 14cfd4e7, dff9d6b7]`. All 3 subclaims evaluated as `SUPPORTED` $\to$ Final `SUPPORTED` (Correct).
- **Current Arm A:** Query builder acronym normalization expanded `"CSSS"` to `"Central Sector Scheme of Scholarship for College and University Students"`. Vector similarity rank-0 chunk shifted to `080951c9` (score 0.6874). Chunk `080951c9` lacked the explicit clause regarding State Education Board distribution, so Subclaim 0 was marked `INSUFFICIENT_EVIDENCE`. Multi-claim aggregation decided `PARTIALLY_SUPPORTED` (Incorrect).
- **Verified Cause:** Upstream retrieval candidate shift resulting from acronym expansion.

#### 2. BENCH-CSS-013 (CSSS, Gold: CONTRADICTED) — Loss
- **Claim:** CSSS applications must be submitted solely through handwritten postcards mailed to the Prime Minister's Office.
- **Historical A0:** Retrieved chunks `[dff9d6b7, 36c4cd8d, f404d785]`. Chunk `36c4cd8d` explicitly stated online submission on the National Scholarship Portal. Model identified direct contradiction $\to$ `CONTRADICTED` (Correct).
- **Current Arm A:** Acronym expansion pulled chunk `d9a07ce4` to rank 0 with similarity 0.3589. The text stated: *"Physical application would not be accepted. The online applications would be verified at two levels..."* The 4B LLM (`qwen3:4b-instruct`) misread the negative phrasing ("Physical application would not be accepted") and hallucinated `SUPPORTS`, leading to a false positive $\to$ `SUPPORTED` (Incorrect).
- **Verified Cause:** Upstream retrieval candidate shift combined with LLM negative-phrasing comprehension failure.

#### 3. BENCH-CSS-017 (CSSS, Gold: SUPPORTED) — Gain
- **Claim:** Students must have an active bank account linked with Aadhaar to receive scholarship disbursement via DBT mode.
- **Historical A0:** Subclaim 0 retrieval scores peaked at 0.5885, leading to `INSUFFICIENT_EVIDENCE`. Primary claim mapped to Subclaim 0 $\to$ Final `INSUFFICIENT_EVIDENCE` (Incorrect).
- **Current Arm A:** Acronym expansion retrieved chunk `080951c9` with similarity 0.6607 and 0.6329, which directly confirmed the Aadhaar-linked bank account requirement. Subclaim 0 was decided as `SUPPORTED`. Primary claim mapped to Subclaim 0 $\to$ Final `SUPPORTED` (Correct).
- **Verified Cause:** Upstream retrieval improvement resulting from acronym expansion.

#### 4. BENCH-PMA-017 (PMAY-U, Gold: SUPPORTED) — Neutral Shift
- **Claim:** Under PMAY-U BLC vertical, beneficiaries must submit land ownership documents and building plans to ULB for approval.
- **Historical A0:** Weak retrieval scores (0.4472) left both subclaims as `INSUFFICIENT_EVIDENCE` $\to$ Final `INSUFFICIENT_EVIDENCE` (Incorrect).
- **Current Arm A:** Acronym expansion (`PMAY-U -> Pradhan Mantri Awas Yojana Urban`) elevated Subclaim 1 similarity from 0.4472 to 0.8863 (chunk `b7d612...`). The LLM evaluated building plan submission rules and identified a factual mismatch with the specific wording, deciding Subclaim 1 as `CONTRADICTED` $\to$ Final `CONTRADICTED` (Incorrect).
- **Verified Cause:** Upstream retrieval shift from acronym expansion.

#### 5. BENCH-PMK-013 (PM-KISAN, Gold: CONTRADICTED) — Gain
- **Claim:** Mandatory e-KYC can be completed exclusively by physically submitting notarized paper affidavits.
- **Retrieval Comparison:** **100% Identical Chunk Hashes:** Both Historical $A_0$ and Current Arm A retrieved the exact same chunk sequence `[74159f..., 52d4eb..., 854f3b...]`.
- **Historical A0:** Evaluated in Step 9.2.10.5. Chunk `74159f...` had similarity score 0.9157. Stage C4 matching evaluated chunk 0 as `SUPPORTS` (confidence 0.98), making Subclaim 0 `SUPPORTED` + Subclaim 1 `CONTRADICTED` $\to$ Multi-claim aggregation decided `PARTIALLY_SUPPORTED` (Incorrect).
- **Current Arm A:** Evaluated on current master. Chunk `74159f...` had similarity score 0.8782 (a -0.0375 score drift). Stage C4 evaluated chunk 0 as `NOT_RELEVANT`, leaving Subclaim 0 as `INSUFFICIENT_EVIDENCE` + Subclaim 1 `CONTRADICTED` $\to$ Multi-claim aggregation decided `CONTRADICTED` (Correct).
- **Verified Cause:** Stage C4 claim-evidence matching sensitivity under embedding similarity score drift (fully documented in [Step 9.2.11.2.3 Forensic Audit](file:///d:/Verity%20AI/research/reports/step_9_2_11_2_3_PMK013_forensic_audit.md)).

---

## 6. The 31 Retrieval Differences & Provenance Reconstruction

### 6.1 The Historical Composite Artifact
In Step 9.2.10.6, the evaluation was designed as a targeted remediation run:
- **14 targeted cases** were evaluated live on 2026-11-14 with newly introduced query-builder acronym normalization.
- **86 cases** were carried over verbatim from Step 9.2.10.5 (`eval_dev_ollama_100case_step_9_2_10_5_remediated.jsonl`), which had been evaluated on 2026-11-13 prior to query-builder acronym normalization.

### 6.2 Mechanism of Retrieval Drift
In current master code, `RetrievalQueryBuilder.build` expands abbreviated scheme names in queries:
- `"CSSS"` $\to$ `"Central Sector Scheme of Scholarship for College and University Students"`
- `"PMAY-U"` $\to$ `"Pradhan Mantri Awas Yojana Urban"`

When all 100 cases were evaluated end-to-end on current code in Step 9.2.11.3.4, the 86 historically carried-over cases were evaluated with acronym normalization for the first time:
- Exactly **31 cases** had their retrieved top-3 evidence chunks shift due to the expanded query strings.
- **Breakdown by Scheme:**
  - `National Scholarship Portal - CSSS`: **15 cases**
  - `PM Awas Yojana Urban`: **16 cases**
  - All other schemes (`PM-JAY`, `PM-KISAN`, `PMUY`): **0 cases** (0% retrieval difference, because their scheme names were already fully expressed).
- 4 of the 5 prediction changes occurred within these 31 cases.

### 6.3 Downstream Rule Invariance (Step D.0 Exclusion Precedence)
- Step D.0 exclusion precedence was enabled in both Historical $A_0$ and Current Arm A.
- In DEV, D.0 activated only on `BENCH-CSS-008` and `BENCH-JAY-004`. Both cases predicted `CONTRADICTED` in both Historical $A_0$ and Current Arm A.
- D.0 played **zero role** in the 5 prediction changes.

---

## 7. Validity of the Current-Code Paired $A_1$ Replay

A crucial question for this audit is whether the retrieval drift between Historical $A_0$ and Current Arm A undermines the Step 9.2.11.3.4 temporal retrieval experiment:

> **Finding:** The Step 9.2.11.3.4 experiment is **completely valid and methodologically superior**.

### Why the Current-Code Replay is Valid
1. **Elimination of Confounding:** Historical $A_0$ was an inconsistent composite baseline (14 cases with acronym expansion, 86 cases without). Step 9.2.11.3.4 Arm A eliminated this confounding by running all 100 cases under uniform current code.
2. **Strict Internal Validity:** In Step 9.2.11.3.4, both Arm A (temporal enabled) and Arm B (temporal disabled) were evaluated on the **exact same code commit** (`52235185be18d29d3b8a7e695b819940ece29b38`) with the exact same query builder. Therefore, the $-5.00$ pp drop in accuracy and the $-12.90$ pp drop in Contradicted Recall observed in Arm B were caused **solely** by disabling temporal filtering, with zero query-builder confounding.

---

## 8. Canonical Reference Recommendation

Going forward, Verity AI research and documentation must designate:

### Canonical Baseline Reference: Current-Code Arm A
- **Artifact:** [`data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl)
- **SHA-256:** `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b`
- **Configuration Fingerprint:** `ecc66bcea2705ef7`
- **Key Metrics:** Accuracy: **61.00%**, Balanced Accuracy: **64.49%**, Active Macro F1: **0.5371**, Contradicted Recall: **83.87%**, Supported Precision: **92.59%**.

**Justification:**
1. It possesses 100% uniform codebase provenance (all 100 cases executed under commit `52235185be18d29d3b8a7e695b819940ece29b38`).
2. It eliminates the 86-case composite carry-over artifact from Step 9.2.10.5.
3. It serves as the exact paired control for the $A_1$ temporal ablation (Arm B) and future component ablations ($A_2$ through $A_5$).

---

## 9. Final Audit Verdict

```
================================================================================
FINAL VERDICT:
VERIFIED WITH LIMITATIONS — DIFFERENCES IDENTIFIED
================================================================================
```

### Verdict Justification
1. **Comparable Top-Level Metrics:** Historical $A_0$ and Current Arm A both achieve exactly 61.00% accuracy, 64.49% balanced accuracy, and 83.87% contradicted recall.
2. **Limitations Identified:** Exactly 5 cases shifted predictions (2 losses, 2 gains, 1 neutral shift), yielding an identical net total of 61 correct cases.
3. **Verified Causal Mechanisms:** 4 cases shifted due to upstream retrieval changes introduced by query-builder acronym normalization (which affected 31 cases carried over from Step 9.2.10.5), and 1 case shifted due to Stage C4 embedding score sensitivity.
4. **Experimental Integrity Established:** Current Arm A is confirmed as the authoritative canonical reference baseline for Verity AI.

*Signed,*  
**Independent Senior ML Evaluation Auditor**  
*Verity AI Research & Verification Team*
