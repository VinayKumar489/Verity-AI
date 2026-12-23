# Verity AI — Step 9.2.11.3.6: Current Arm A Metric Reconciliation Report

**Audit Role:** Independent ML Evaluation Auditor  
**Date:** November 18, 2026  
**Audited Subject:** Reconciliation of Weighted F1 Discrepancy for Current-Code Arm A  
**Input Artifacts:**
- Current Arm A Result: [`data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl)  
  SHA-256: `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b`
- Canonical Benchmark: [`data/evaluation/benchmark_dataset.jsonl`](file:///d:/Verity%20AI/data/evaluation/benchmark_dataset.jsonl)  
  SHA-256: `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2`
- Step 9.2.11.3.4 Report: [`research/reports/step_9_2_11_3_4_controlled_A1_temporal_replay.md`](file:///d:/Verity%20AI/research/reports/step_9_2_11_3_4_controlled_A1_temporal_replay.md)
- Step 9.2.11.3.4 Metrics JSON: [`research/reports/step_9_2_11_3_4_reconstructed_metrics.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_3_4_reconstructed_metrics.json)
- Step 9.2.11.3.5 Report: [`research/reports/step_9_2_11_3_5_arm_a_reconciliation_audit.md`](file:///d:/Verity%20AI/research/reports/step_9_2_11_3_5_arm_a_reconciliation_audit.md)
- Step 9.2.11.3.5 Metrics JSON: [`research/reports/step_9_2_11_3_5_arm_a_reconciliation_metrics.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_3_5_arm_a_reconciliation_metrics.json)
- Deliverable Metrics JSON: [`research/reports/step_9_2_11_3_6_arm_a_metrics.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_3_6_arm_a_metrics.json)  
  SHA-256: `2107df9ad042eb8e29a41d2079486109bdda1d483803122b16b7f749be32bb10`
- Audit Script: [`scripts/reconcile_arm_a_metrics.py`](file:///d:/Verity%20AI/scripts/reconcile_arm_a_metrics.py)  
  SHA-256: `760f4278d656049c843388fe5ad270959fff282f0f111014951ff5db6a0f0449`

**Official Audit Verdict:** **`VERIFIED — WEIGHTED F1 DISCREPANCY RESOLVED (CANONICAL VALUE = 0.6228)`**

---

## 1. Executive Summary & Audit Mandate

An independent audit was conducted to resolve the metric discrepancy between the Step 9.2.11.3.4 report and the Step 9.2.11.3.5 report concerning the Weighted F1 score of the current-code Arm A evaluation output:
- **Step 9.2.11.3.4 Report Prose:** Reported Weighted F1 = **`0.6277`**
- **Step 9.2.11.3.5 Report Prose:** Reported Weighted F1 = **`0.6228`**

### Definitive Finding
1. **The Correct Canonical Value is `0.6228`:** Independent mathematical reconstruction directly from the raw 100-case JSONL predictions confirms that the exact unrounded Weighted F1 is **`0.622771`**, which rounds to **`0.6228`** (or **`0.622786` $\to$ `0.6228`** when calculated from rounded 4-decimal per-class F1 components).
2. **Origin of the Discrepancy:** The machine-readable JSON artifact generated during Step 9.2.11.3.4 ([`research/reports/step_9_2_11_3_4_reconstructed_metrics.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_3_4_reconstructed_metrics.json)) **already contained the correct value `0.6228`**. The discrepancy was introduced solely as a manual prose transcription error during the drafting of the Step 9.2.11.3.4 Markdown report (`step_9_2_11_3_4_controlled_A1_temporal_replay.md`), where the author mistakenly added the active macro F1 delta ($+0.0033$) to Historical $A_0$'s weighted F1 ($0.6274 + 0.0033 = 0.6277$).
3. **Confusion Matrix & Zero Other Discrepancies:** The 6-class confusion matrix is **100% verified and identical** across all artifacts. Every other metric (Accuracy, Balanced Accuracy, Per-Class Precision/Recall/F1, Active-Class Macro F1, Contradicted Recall, Supported Precision) matches bit-for-bit across all JSON artifacts.

---

## 2. Checksum Verification Ledger

Prior to executing metrics reconstruction, all canonical input files were verified against their authoritative cryptographic digests:

| File Description | File Path | Expected SHA-256 | Actual SHA-256 | Verification Status |
| :--- | :--- | :--- | :--- | :---: |
| **Canonical Benchmark** | [`data/evaluation/benchmark_dataset.jsonl`](file:///d:/Verity%20AI/data/evaluation/benchmark_dataset.jsonl) | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | **PASS** |
| **Current Arm A Result** | [`data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl) | `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b` | `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b` | **PASS** |

No files or labels were modified. Zero TEST access occurred.

---

## 3. Reconstructed Confusion Matrix & Class Breakdown

The 6-class confusion matrix reconstructed directly from the 100 raw predictions in `eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl` against `benchmark_dataset.jsonl` (DEV partition):

### 3.1 Reconstructed 6-Class Confusion Matrix
*Rows: Ground Truth Expected Category | Columns: System Predicted Category*

| Gold \ Predicted | SUPPORTED | CONTRADICTED | PARTIALLY_SUPPORTED | INSUFFICIENT_EVIDENCE | CONFLICTING | TEMPORALLY_UNDET | Total Gold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SUPPORTED** | **25** | 11 | 8 | 10 | 0 | 0 | 54 |
| **CONTRADICTED** | 1 | **26** | 2 | 2 | 0 | 0 | 31 |
| **PARTIALLY_SUPPORTED** | 1 | 1 | **3** | 1 | 0 | 0 | 6 |
| **INSUFFICIENT_EVIDENCE** | 0 | 2 | 0 | **7** | 0 | 0 | 9 |
| **CONFLICTING** | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **TEMPORALLY_UNDET** | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total Predicted** | 27 | 40 | 13 | 20 | 0 | 0 | 100 |

**Verification Status:** **CONFIRMED CORRECT.** Exactly matches the confusion matrix published in Step 9.2.11.3.4 and Step 9.2.11.3.5.

### 3.2 Per-Class Components
- **SUPPORTED ($N_{\text{gold}} = 54, N_{\text{pred}} = 27$):**
  - $\text{TP} = 25, \text{FP} = 2, \text{FN} = 29$
  - $\text{Precision} = \frac{25}{27} \approx 0.9259259 \implies \mathbf{0.9259}$
  - $\text{Recall} = \frac{25}{54} \approx 0.4629630 \implies \mathbf{0.4630}$
  - $\text{F1} = \frac{2 \times 25}{27 + 54} = \frac{50}{81} \approx 0.6172840 \implies \mathbf{0.6173}$
- **CONTRADICTED ($N_{\text{gold}} = 31, N_{\text{pred}} = 40$):**
  - $\text{TP} = 26, \text{FP} = 14, \text{FN} = 5$
  - $\text{Precision} = \frac{26}{40} = 0.6500 \implies \mathbf{0.6500}$
  - $\text{Recall} = \frac{26}{31} \approx 0.8387097 \implies \mathbf{0.8387}$
  - $\text{F1} = \frac{2 \times 26}{40 + 31} = \frac{52}{71} \approx 0.7323944 \implies \mathbf{0.7324}$
- **PARTIALLY_SUPPORTED ($N_{\text{gold}} = 6, N_{\text{pred}} = 13$):**
  - $\text{TP} = 3, \text{FP} = 10, \text{FN} = 3$
  - $\text{Precision} = \frac{3}{13} \approx 0.2307692 \implies \mathbf{0.2308}$
  - $\text{Recall} = \frac{3}{6} = 0.5000 \implies \mathbf{0.5000}$
  - $\text{F1} = \frac{2 \times 3}{13 + 6} = \frac{6}{19} \approx 0.3157895 \implies \mathbf{0.3158}$
- **INSUFFICIENT_EVIDENCE ($N_{\text{gold}} = 9, N_{\text{pred}} = 20$):**
  - $\text{TP} = 7, \text{FP} = 13, \text{FN} = 2$
  - $\text{Precision} = \frac{7}{20} = 0.3500 \implies \mathbf{0.3500}$
  - $\text{Recall} = \frac{7}{9} \approx 0.7777778 \implies \mathbf{0.7778}$
  - $\text{F1} = \frac{2 \times 7}{20 + 9} = \frac{14}{29} \approx 0.4827586 \implies \mathbf{0.4828}$
- **CONFLICTING ($N_{\text{gold}} = 0, N_{\text{pred}} = 0$):** $\text{F1} = 0.0$
- **TEMPORALLY_UNDETERMINED ($N_{\text{gold}} = 0, N_{\text{pred}} = 0$):** $\text{F1} = 0.0$

---

## 4. Mathematical Reconstruction of Weighted F1

Weighted F1 weights each class's F1 score by its support (number of ground truth cases in that class) over total benchmark cases ($N = 100$):

$$\text{Weighted F1} = \sum_{c \in \mathcal{C}} \frac{N_{\text{gold}, c}}{N_{\text{total}}} \cdot \text{F1}_c$$

### 4.1 Calculation Using Standard 4-Decimal Component Rounding
$$\begin{aligned}
\text{Weighted F1} &= \frac{54 \times 0.6173 + 31 \times 0.7324 + 6 \times 0.3158 + 9 \times 0.4828}{100} \\
&= \frac{33.3342 + 22.7044 + 1.8948 + 4.3452}{100} \\
&= \frac{62.2786}{100} = \mathbf{0.622786} \implies \mathbf{0.6228}
\end{aligned}$$

### 4.2 Calculation Using Exact Unrounded Rational Fractions
$$\begin{aligned}
\text{Weighted F1} &= \frac{1}{100} \left[ 54 \left(\frac{50}{81}\right) + 31 \left(\frac{52}{71}\right) + 6 \left(\frac{6}{19}\right) + 9 \left(\frac{14}{29}\right) \right] \\
&= \frac{1}{100} \left[ \frac{100}{3} + \frac{1612}{71} + \frac{36}{19} + \frac{126}{29} \right] \\
&= \frac{1}{100} [ 33.333333 + 22.704225 + 1.894737 + 4.344828 ] \\
&= \frac{62.277123}{100} = \mathbf{0.62277123} \implies \mathbf{0.6228}
\end{aligned}$$

Under both rounding methods, the four-decimal rounded value is strictly and unambiguously **`0.6228`**.

---

## 5. Root-Cause Analysis of the `0.6277` Discrepancy

Why did the Step 9.2.11.3.4 report state `0.6277`?

```
[DISCREPANCY TRACE AUDIT]
1. Machine-Readable JSON Artifacts:
   - step_9_2_11_3_4_reconstructed_metrics.json -> "weighted_f1": 0.6228 (CORRECT)
   - step_9_2_11_3_5_arm_a_reconciliation_metrics.json -> "weighted_f1": 0.6228 (CORRECT)
2. Prose / Markdown Artifacts:
   - step_9_2_11_3_5_arm_a_reconciliation_audit.md -> 0.6228 (CORRECT)
   - step_9_2_11_3_4_controlled_A1_temporal_replay.md -> 0.6277 (PROSE TYPO)
```

### Forensic Reconstruction of the Prose Typo
1. In Historical $A_0$ (Step 9.2.10.6), the canonical Weighted F1 was **`0.6274`**.
2. When comparing Active Macro F1 between Historical $A_0$ and Current Arm A:
   $$\text{Macro F1}_{\text{Current}} (0.5371) - \text{Macro F1}_{\text{Historical}} (0.5338) = \mathbf{+0.0033}$$
3. During manual composition of the Step 9.2.11.3.4 markdown text, the author erroneously applied this $+0.0033$ delta to Historical $A_0$'s Weighted F1:
   $$0.6274 + 0.0033 = \mathbf{0.6277}$$
4. This value was manually typed into the Markdown table (lines 43 and 134), creating a discrepancy with the code-generated JSON output in `step_9_2_11_3_4_reconstructed_metrics.json` (which already held the correct value `0.6228`).
5. Step 9.2.11.3.5 correctly computed and reported `0.6228` in both its audit report and JSON deliverable.

---

## 6. Audit of All Other Metrics Across Reports

To ensure complete experimental integrity, an exhaustive automated cross-check was run comparing all metrics across Step 9.2.11.3.4, Step 9.2.11.3.5, and the raw recomputed dataset:

| Metric Name | Step 9.2.11.3.4 JSON | Step 9.2.11.3.4 MD | Step 9.2.11.3.5 JSON | Step 9.2.11.3.5 MD | Recomputed Truth | Cross-Audit Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Accuracy (Completed)** | 0.6100 | 61.00% | 0.6100 | 61.00% | 0.6100 | **MATCH** |
| **Accuracy (Benchmark)** | 0.6100 | 61.00% | 0.6100 | 61.00% | 0.6100 | **MATCH** |
| **Balanced Accuracy** | 0.6449 | 64.49% | 0.6449 | 64.49% | 0.6449 | **MATCH** |
| **Active Macro Prec** | 0.5392 | 53.92% | 0.5392 | 53.92% | 0.5392 | **MATCH** |
| **Active Macro Recall** | 0.6449 | 64.49% | 0.6449 | 64.49% | 0.6449 | **MATCH** |
| **Active Macro F1** | 0.5371 | 0.5371 | 0.5371 | 0.5371 | 0.5371 | **MATCH** |
| **All-Class Macro F1** | 0.3580 | 0.3580 | 0.3580 | 0.3580 | 0.3580 | **MATCH** |
| **Supported Precision** | 0.9259 | 92.59% | 0.9259 | 92.59% | 0.9259 | **MATCH** |
| **Supported Recall** | 0.4630 | 46.30% | 0.4630 | 46.30% | 0.4630 | **MATCH** |
| **Contradicted Precision**| 0.6500 | 65.00% | 0.6500 | 65.00% | 0.6500 | **MATCH** |
| **Contradicted Recall** | 0.8387 | 83.87% | 0.8387 | 83.87% | 0.8387 | **MATCH** |
| **Weighted Precision** | 0.7468 | 74.69% | 0.7468 | 74.68% | 0.7468 | **MATCH (±0.01% rounding)** |
| **Weighted Recall** | 0.6100 | 61.00% | 0.6100 | 61.00% | 0.6100 | **MATCH** |
| **Weighted F1** | **0.6228** | **0.6277 (Typo)**| **0.6228** | **0.6228** | **0.6228** | **RESOLVED (True = 0.6228)** |

Zero other substantive discrepancies exist.

---

## 7. Verified Canonical Metric Set for Current Arm A

For all future steps, ablation studies, and documentation in Verity AI, the authoritative canonical metrics for **Current Arm A** (`eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`) are:

```json
{
  "total_benchmark_cases": 100,
  "completed_cases": 100,
  "execution_completion_rate": 1.0,
  "accuracy": 0.6100,
  "balanced_accuracy": 0.6449,
  "active_class_macro_precision": 0.5392,
  "active_class_macro_recall": 0.6449,
  "active_class_macro_f1": 0.5371,
  "all_class_macro_f1": 0.3580,
  "weighted_precision": 0.7468,
  "weighted_recall": 0.6100,
  "weighted_f1": 0.6228,
  "supported_precision": 0.9259,
  "supported_recall": 0.4630,
  "contradicted_precision": 0.6500,
  "contradicted_recall": 0.8387,
  "configuration_fingerprint": "ecc66bcea2705ef7"
}
```

---

## 8. Final Audit Verdict

```
================================================================================
FINAL VERDICT:
VERIFIED — WEIGHTED F1 DISCREPANCY RESOLVED (CANONICAL VALUE = 0.6228)
================================================================================
```

*Signed,*  
**Independent Senior ML Evaluation Auditor**  
*Verity AI Research & Verification Team*
