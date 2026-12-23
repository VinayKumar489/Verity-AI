# Verity AI — Step 9.2.11.12.2: A4.1 Formal Closure Addendum and Errata

**Addendum Step:** 9.2.11.12.2  
**Auditor Role:** Senior ML Research Engineer, Metadata Architecture Specialist, and Reproducibility Auditor  
**Date:** 2026-11-25  
**Git Commit:** `52235185be18d29d3b8a7e695b819940ece29b38`  
**Reference Document:** `docs/research/step_9_2_11_12_1_A4_1_final_metric_reconciliation.md`  
**A4.1 Final Closure Verdict:** **`RECONCILED WITH DOCUMENTED LIMITATIONS`**  
**A4.1 Final Architecture Recommendation:** **`KEEP ENABLED WITH LIMITATIONS`**  

---

## 1. Objective and Scope

This addendum performs two narrowly scoped reporting corrections to formally close Component A4.1 (Runtime Scheme Alias Normalization) prior to embarking on Component A4.2:
1. Documentation of the numerical precision convention for Arm 4 Active Macro F1 (0.4994 vs 0.4995).
2. Clarification of the frozen corpus chunk inventory (correcting "64 chunks" to the authoritative 1,114 chunks).

No inference was rerun, and all historical raw result files remain cryptographically frozen and unmodified.

---

## 2. Erratum 1: Active Macro F1 Precision Convention

### Finding:
In Step 9.2.11.12.1, Arm 4 Active Macro F1 was reported as `0.4995`. A high-precision calculation of the authoritative Arm 4 confusion matrix yields:
$$\text{Active Macro F1} = 0.49943091391367256$$
When rounded directly to four decimal places, this value is **`0.4994`**.

### Root Cause Analysis:
The discrepancy arises from two differing rounding conventions:
1. **Unrounded Exact Arithmetic (Authoritative):**
   - SUPPORTED F1: $\frac{12}{25} = 0.4800000000$
   - CONTRADICTED F1: $\frac{56}{77} = 0.7272727272...$
   - PARTIALLY_SUPPORTED F1: $\frac{4}{13} = 0.3076923076...$
   - INSUFFICIENT_EVIDENCE F1: $\frac{14}{29} = 0.4827586206...$
   - Unrounded Mean: $\frac{0.480000 + 0.727273 + 0.307692 + 0.482759}{4} = 0.4994309139... \to \mathbf{0.4994}$
2. **Intermediate Per-Class Rounded Arithmetic (Step 9.2.11.12.1 Report):**
   - If each per-class F1 is first rounded to 4 decimals ($0.4800, 0.7273, 0.3077, 0.4828$):
     $$\frac{0.4800 + 0.7273 + 0.3077 + 0.4828}{4} = \frac{1.9978}{4} = 0.499450 \to \mathbf{0.4995}$$

### Erratum Notice:
Both calculations are mathematically transparent and stem from identical underlying raw counts. For maximum scientific precision, the authoritative unrounded value rounded to four decimal places is **`0.4994`**.

---

## 3. Erratum 2: Frozen Corpus Chunk Count Clarification

### Finding:
Step 9.2.11.12.1 text (Section 9) inadvertently stated that `data/vector_store/chunks.json` contains "All 64 corpus chunks". This was an isolated prose transcription error.

### Authoritative Corpus Inventory:
Direct inspection of the immutable frozen vector store and chunk store confirms:
- **Total Chunks in `chunks.json`:** **`1,114` chunks** (JSON `count` field: 1114, array length: 1114).
- **Embedding Dimension:** `384` (matching `intfloat/multilingual-e5-small`).
- **Indexed Source Documents:** `14` distinct official PDF files (representing 14 source IDs).
- **Source Registry Scope:** `19` sources cataloged in `data/sources.csv`.
- **Scheme Breakdown across 1,114 Chunks:**
  - `PM Awas Yojana Urban`: 833 chunks (74.8%)
  - `PM-KISAN`: 106 chunks (9.5%)
  - `National Scholarship Portal - CSSS`: 96 chunks (8.6%)
  - `PM Ujjwala Yojana`: 70 chunks (6.3%)
  - `Ayushman Bharat PM-JAY`: 9 chunks (0.8%)
- **Origin of "64":** The number 64 does not represent total corpus size. It appears in the configuration as `chunk_overlap: 64` (the 64-token sliding window overlap in `configs/default.yaml`). The prose author inadvertently conflated the token overlap parameter with total chunk count.

---

## 4. Formal A4.1 Closure Sign-Off

Component A4.1 (Runtime Scheme Alias Normalization) is hereby **formally closed**.
- **Final Verdict:** **`RECONCILED WITH DOCUMENTED LIMITATIONS`**
- **Architecture Recommendation:** **`KEEP ENABLED WITH LIMITATIONS`**
- **Next Stage:** Proceed to Step 9.2.11.13 (A4.2 Architecture Audit).

**Signed,**  
*Senior ML Research Engineer & Reproducibility Auditor*  
*Verity AI Research & Verification Team*

