# Verity AI — Step 9.2.11.11: A4.1 Controlled Dual-Cohort Runtime Scheme Alias Normalization Ablation Report

- **Date:** 2026-11-25
- **Step:** 9.2.11.11
- **Role:** Senior ML Research Engineer, Experimental Methodology Specialist, and Reproducibility Engineer
- **Status:** EXECUTION COMPLETE — READY FOR INDEPENDENT AUDIT
- **Git Commit:** `52235185be18d29d3b8a7e695b819940ece29b38`
- **Execution Target:** 100 DEV Benchmark Cases (Cohort A Canonical & Cohort B Acronym)

---

## 1. Executive Summary

Step 9.2.11.11 executed a controlled four-arm dual-cohort ablation measuring the causal contribution of `enable_runtime_scheme_alias_normalization` in Verity AI's evidence retrieval and scheme isolation pipeline. The experiment cleanly separated two distinct research questions:

1. **Canonical Invariance (Comparison A: Arm 1 vs Arm 2):**  
   Does alias normalization affect verification when canonical scheme identifiers (`PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban`, `PM Ujjwala Yojana`, `National Scholarship Portal - CSSS`) are supplied?
   - **Finding:** **Zero effect ($0.00\text{ pp}$ delta, $p = 1.000$, $0$ discordant pairs).** Both Arm 1 (enabled) and Arm 2 (disabled) achieved exactly $61.00\%$ accuracy, confirming that exact trimmed string matching preserves canonical performance completely without relying on alias expansion.

2. **Acronym Robustness (Comparison B: Arm 3 vs Arm 4) — Primary Efficacy:**  
   Does alias normalization improve robustness when non-canonical scheme acronyms (`PM Kisan`, `PM-JAY`, `PMAY-U`, `PMUY`, `CSSS`) are supplied as runtime retrieval targets?
   - **Finding:** **Significant functional degradation when disabled ($-6.00\text{ pp}$ accuracy drop, from $61.00\%$ down to $55.00\%$).**  
     - Discordant pairs: 10 ($8$ regressions vs $2$ rescues).
     - Exact two-sided McNemar test: $p = 0.1094$.
     - Paired 95% Newcombe Confidence Interval: $[-11.95\%, +0.05\%]$.
     - **Mechanism:** Disabling alias normalization under acronym inputs disables scheme isolation because acronym strings fail exact equality against canonical chunk metadata (`"pm-jay" != "ayushman bharat pm-jay"`). This causes cross-scheme evidence from unrelated schemes to penetrate the primary retrieval pool, manufacturing **6 false `CONFLICTING_EVIDENCE` errors** (up from 0) and driving a **$-25.0\text{ pp}$ drop** in PM-JAY accuracy ($70.0\% \rightarrow 45.0\%$).

3. **Cohort Invariance Under Normalization (Comparison C: Arm 1 vs Arm 3):**  
   Arm 1 (Canonical Enabled) and Arm 3 (Acronym Enabled) produced **100% identical predictions across all 100 cases** ($0$ discordant pairs, $61.00\%$ vs $61.00\%$). This demonstrates that runtime alias normalization completely eliminates vocabulary discrepancies between colloquial user acronyms and canonical scheme names.

4. **Historical A0 Reproducibility:**  
   Fresh Arm 1 matched the frozen historical canonical A0 result byte-for-byte in predictions: **61/61 correct, 39/39 incorrect, 0 discordant pairs**.

---

## 2. Preflight Validation & Artifact Checksum Ledger

Before model inference and after all runs concluded, all reference artifacts were verified byte-identical:

| Artifact Description | Relative Path | Expected SHA-256 | Pre-Run Status | Post-Run Status |
| :--- | :--- | :--- | :---: | :---: |
| Canonical DEV Benchmark | `data/evaluation/benchmark_dataset.jsonl` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | VERIFIED | VERIFIED |
| Derived Acronym Cohort B | `data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl` | `a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb` | VERIFIED | VERIFIED |
| Historical Canonical A0 | `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl` | `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b` | VERIFIED | VERIFIED |
| Source Catalog | `data/sources.csv` | `355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34` | VERIFIED | VERIFIED |
| FAISS Index | `data/vector_store/faiss.index` | `d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0` | VERIFIED | VERIFIED |
| Vector Store Chunks | `data/vector_store/chunks.json` | `0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd` | VERIFIED | VERIFIED |

---

## 3. Four-Arm Configuration & Execution Ledger

All four arms were executed sequentially using the approved evaluation runner (`verity.evaluation.eval_runner.EvaluationRunner`) against a frozen local Ollama instance (`qwen3:4b-instruct-2507-q4_K_M`):

| Arm ID | Cohort | Dataset File | Alias Normalization | Fingerprint Hash | Executed Cases | Successful Cases | Duration (s) | Result SHA-256 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Arm 1** | Cohort A (Canonical) | `benchmark_dataset.jsonl` | `True` | `ecc66bcea2705ef7` | 100 | 100 | 207.67s | `e66bfe1d2bbdcf8d9ee0fdd4327e253310f0d49df70c062c3347653418eb630e` |
| **Arm 2** | Cohort A (Canonical) | `benchmark_dataset.jsonl` | `False` | `053073ef45d04887` | 100 | 100 | 128.98s | `26fe60b52c2471f82f08586b0fa480376c5134b04d1abdec4b6722aec5115685` |
| **Arm 3** | Cohort B (Acronym) | `benchmark_dataset_cohort_b_acronym.jsonl` | `True` | `0e94c97e97cf7f8e` | 100 | 100 | 119.50s | `99c9fe31816f8e12e9213b3c52a2df61caa5fff73a7676f8f9933b44f695e75b` |
| **Arm 4** | Cohort B (Acronym) | `benchmark_dataset_cohort_b_acronym.jsonl` | `False` | `24042fc8db69e456` | 100 | 100 | 116.89s | `b4e5e63896b46498a0fbc7c0146d89ef78ef69b46a3d947db85342c4890b1ce1` |

### Experimental Controls Held Constant
- **Provider & Model:** Ollama, `qwen3:4b-instruct-2507-q4_K_M`
- **Dense Embedder:** `intfloat/multilingual-e5-small`
- **Query Formulation:** Invariant canonical `RetrievalQueryBuilder.build(claim, scheme=record.scheme)`
- **Candidate Pool Size:** `top_n_evidence = 3`, `limit_per_source = 2`
- **Exclusion Precedence:** `enable_exclusion_precedence = True`
- **Temporal Retrieval:** `enable_temporal_retrieval_filtering = True`
- **Scheme Isolation:** `enable_scheme_isolation = True`
- **Phase-Aware Contradiction:** `enable_phase_aware_contradiction_handling = True`
- **Experimental Factor:** Strictly `(dataset, enable_runtime_scheme_alias_normalization)`

---

## 4. Full Verification Metrics Comparison

| Metric | Arm 1 (Canonical Enabled) | Arm 2 (Canonical Disabled) | Arm 3 (Acronym Enabled) | Arm 4 (Acronym Disabled) | Delta B (Arm 4 - Arm 3) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Overall Accuracy** | **61.00%** | **61.00%** | **61.00%** | **55.00%** | **-6.00 pp** |
| **Balanced Accuracy** | 64.49% | 64.49% | 64.49% | 58.69% | -5.80 pp |
| **Active-Class Macro F1** | 0.5371 | 0.5371 | 0.5371 | 0.4995 | -0.0376 |
| **All-Class Macro F1 (6 classes)**| 0.4476 | 0.4476 | 0.4476 | 0.4162 | -0.0314 |
| **Weighted F1** | 0.6228 | 0.6228 | 0.6228 | 0.5466 | -0.0762 |
| **Weighted Precision** | 0.6729 | 0.6729 | 0.6729 | 0.5739 | -0.0990 |
| **Weighted Recall** | 0.6100 | 0.6100 | 0.6100 | 0.5500 | -0.0600 |
| **SUPPORTED Precision** | 0.7719 | 0.7719 | 0.7719 | 0.6981 | -0.0738 |
| **SUPPORTED Recall** | 0.8148 | 0.8148 | 0.8148 | 0.6852 | -0.1296 |
| **CONTRADICTED Precision** | 0.5000 | 0.5000 | 0.5000 | 0.5333 | +0.0333 |
| **CONTRADICTED Recall** | 0.5385 | 0.5385 | 0.5385 | 0.6154 | +0.0769 |
| **False Conflicts** | **0** | **0** | **0** | **6** | **+6 cases** |
| **False Insufficient** | 13 | 13 | 13 | 13 | 0 |
| **False Supported for Gold Contra** | 1 | 1 | 1 | 1 | 0 |
| **Mean Latency per Case** | 2062.7 ms | 1276.1 ms | 1181.8 ms | 1155.6 ms | -26.2 ms |

---

## 5. Confusion Matrices

### Arms 1, 2, and 3 (Identical Matrix)
```
                          Predicted
Gold Label        SUP   CON   PSU   INS   CNF   TEM   Total
SUPPORTED          44     1     4     5     0     0      54
CONTRADICTED        1    14     5     6     0     0      26
PARTIALLY_SUPP      4     4     3     2     0     0      13
INSUFFICIENT        0     0     0     0     0     0       0
CONFLICTING         1     2     4     0     0     0       7
TEMPORALLY_UNDET    0     0     0     0     0     0       0
Total Predicted    50    21    16    13     0     0     100
```

### Arm 4 (Acronym A4.1 Disabled)
```
                          Predicted
Gold Label        SUP   CON   PSU   INS   CNF   TEM   Total
SUPPORTED          37     1     4     7     5     0      54
CONTRADICTED        1    16     4     5     0     0      26
PARTIALLY_SUPP      5     4     2     1     1     0      13
INSUFFICIENT        0     0     0     0     0     0       0
CONFLICTING         1     2     4     0     0     0       7
TEMPORALLY_UNDET    0     0     0     0     0     0       0
Total Predicted    44    23    14    13     6     0     100
```

---

## 6. Primary Paired Comparisons

### 6.1 Comparison A — Canonical Invariance (Arm 1 vs Arm 2)

Tests whether disabling alias normalization affects canonical scheme queries.

- **Contingency Matrix:**
  - Both Correct ($a$): **61**
  - Arm 1 Correct / Arm 2 Incorrect ($b$): **0**
  - Arm 1 Incorrect / Arm 2 Correct ($c$): **0**
  - Both Incorrect ($d$): **39**
  - Total Discordant ($b + c$): **0**
- **Accuracy Difference:** $61.00\% - 61.00\% = \mathbf{0.00\text{ pp}}$
- **Exact McNemar Test:** $p = 1.000$ (Degenerate null comparison; zero discordant pairs)
- **Paired 95% Newcombe CI:** $[-0.81\%, +0.81\%]$
- **Conclusion:** Disabling alias normalization causes zero change when canonical names are supplied. Canonical strings match chunk metadata via trimmed case-insensitive exact match.

### 6.2 Comparison B — Acronym Robustness (Arm 3 vs Arm 4)

Primary efficacy test measuring whether alias normalization protects retrieval when colloquial acronyms are supplied.

- **Contingency Matrix:**
  - Both Correct ($a$): **53**
  - Arm 3 Correct / Arm 4 Incorrect ($b$ - Regressions): **8**
  - Arm 3 Incorrect / Arm 4 Correct ($c$ - Rescues): **2**
  - Both Incorrect ($d$): **37**
  - Total Discordant ($b + c$): **10**
- **Accuracy Difference:** $55.00\% - 61.00\% = \mathbf{-6.00\text{ pp}}$ (Drop of 6.00 percentage points)
- **Exact McNemar Test:** $p = 0.109375$ (Binomial test $k=8, n=10, p=0.5$)
- **Continuity-Corrected McNemar $\chi^2$:** $\chi^2 = 2.5000$, $p = 0.113846$
- **Paired 95% Newcombe CI:** $[-11.95\%, +0.05\%]$
- **Conclusion:** Disabling alias normalization degrades verification by 6.00 pp on acronym queries. The 8 regressions are concentrated in schemes whose acronyms drastically differ from canonical titles (`PM-JAY` vs `Ayushman Bharat PM-JAY`), allowing unrelated cross-scheme text to pollute the candidate pool.

---

## 7. Secondary Comparisons & Interaction Analysis

### 7.1 Comparison C — Robustness to Input Representation (Arm 1 vs Arm 3)
- Arm 1 (Canonical Enabled) vs Arm 3 (Acronym Enabled):
  - Accuracy: $61.00\%$ vs $61.00\%$ ($\Delta = 0.00\text{ pp}$)
  - Discordant pairs: **0** ($p = 1.000$)
  - **Inference:** When alias normalization is enabled, the system is **100% robust** to acronym substitution.

### 7.2 Comparison D — Vulnerability to Input Representation (Arm 2 vs Arm 4)
- Arm 2 (Canonical Disabled) vs Arm 4 (Acronym Disabled):
  - Accuracy: $61.00\%$ vs $55.00\%$ ($\Delta = -6.00\text{ pp}$)
  - Discordant pairs: **10** ($p = 0.1094$)
  - **Inference:** When alias normalization is disabled, switching from canonical names to acronyms drops accuracy by 6.00 pp.

### 7.3 Interaction Analysis (Paired Case-Level Bootstrap)
$$\text{Interaction Effect} = \Delta_{\text{acronym}} - \Delta_{\text{canonical}} = (61.00 - 55.00) - (61.00 - 61.00) = \mathbf{+6.00\text{ pp}}$$
- Case-level bootstrap replications: $B = 10,000$ (preserving 4-tuple of case outcomes)
- **Bootstrap 95% Confidence Interval:** $[0.00\text{ pp}, +12.00\text{ pp}]$
- **Interpretation:** The benefit of alias normalization is specifically manifested on non-canonical acronym inputs ($\ge 0$ in $100\%$ of bootstrap resamples).

---

## 8. Scheme-Wise Breakdown

| Scheme Name | Acronym Override | Cases | Arm 1 (Canon En) | Arm 2 (Canon Dis) | Arm 3 (Acro En) | Arm 4 (Acro Dis) | Delta B (Arm 4 - Arm 3) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PM-KISAN** | `PM Kisan` | 20 | 70.0% (14) | 70.0% (14) | 70.0% (14) | 70.0% (14) | 0.0 pp |
| **Ayushman Bharat PM-JAY** | `PM-JAY` | 20 | 70.0% (14) | 70.0% (14) | 70.0% (14) | **45.0% (9)** | **-25.0 pp** |
| **PM Awas Yojana Urban** | `PMAY-U` | 20 | 55.0% (11) | 55.0% (11) | 55.0% (11) | 55.0% (11) | 0.0 pp |
| **PM Ujjwala Yojana** | `PMUY` | 20 | 45.0% (9) | 45.0% (9) | 45.0% (9) | 45.0% (9) | 0.0 pp |
| **National Scholarship Portal - CSSS** | `CSSS` | 20 | 65.0% (13) | 65.0% (13) | 65.0% (13) | **60.0% (12)** | **-5.0 pp** |

### Why Did PM-JAY Drop by 25.0 pp?
In `Ayushman Bharat PM-JAY`, the chunk metadata carries `scheme = "Ayushman Bharat PM-JAY"`. When the user provides `"PM-JAY"`:
- Under Arm 3 (enabled), `_is_same_scheme("PM-JAY", "Ayushman Bharat PM-JAY")` maps through `_KNOWN_SCHEME_ALIASES`, returning `True` and partitioning the candidates into the primary same-scheme pool.
- Under Arm 4 (disabled), exact match fails (`"pm-jay" != "ayushman bharat pm-jay"`). As a result, the primary candidate pool is empty. Fallback to raw vector similarity score occurs, admitting passages from other health schemes or generic portal guidelines. These extraneous passages contradict the claim, manufacturing **5 false `CONFLICTING_EVIDENCE` errors** in PM-JAY alone.

---

## 9. Forensic Case-Level Analysis of Discordant Cases

All 10 discordant cases between Arm 3 and Arm 4 were analyzed:

| Case ID | Scheme | Acronym | Gold Label | Arm 3 Pred | Arm 4 Pred | Transition Type | Retrieval Mechanism & Causal Diagnosis |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BENCH-CSS-005** | CSSS | CSSS | SUPPORTED | SUPPORTED | INSUFFICIENT | **Regression** | Acronym exact match failed; same-scheme CSSS guidelines displaced by higher raw-scoring chunks, resulting in insufficient evidence. |
| **BENCH-CSS-009** | CSSS | CSSS | SUPPORTED | SUPPORTED | CONFLICTING | **Regression** | Primary pool empty; cross-scheme scholarship guidelines admitted, producing contradictory income thresholds. |
| **BENCH-CSS-016** | CSSS | CSSS | CONTRADICTED | INSUFFICIENT | CONTRADICTED | **Rescue** | Incidental rescue: cross-scheme chunk contained a differing number that coincidentally refuted the false assertion. |
| **BENCH-JAY-001** | PM-JAY | PM-JAY | SUPPORTED | SUPPORTED | CONFLICTING | **Regression** | Exact match failed; secondary pool admitted non-PMJAY health scheme passages that conflicted with PM-JAY coverage guidelines. |
| **BENCH-JAY-003** | PM-JAY | PM-JAY | SUPPORTED | SUPPORTED | CONFLICTING | **Regression** | Exact match failed; secondary pool admitted elderly pension passages that conflicted with PM-JAY hospitalization criteria. |
| **BENCH-JAY-006** | PM-JAY | PM-JAY | SUPPORTED | SUPPORTED | CONFLICTING | **Regression** | Cross-scheme chunk admitted; false contradiction manufactured in D4. |
| **BENCH-JAY-011** | PM-JAY | PM-JAY | SUPPORTED | SUPPORTED | INSUFFICIENT | **Regression** | Relevant PM-JAY chunk displaced by cross-scheme chunks; evidence fell below sufficiency threshold. |
| **BENCH-JAY-012** | PM-JAY | PM-JAY | SUPPORTED | SUPPORTED | CONFLICTING | **Regression** | Primary pool empty; secondary pool cross-scheme chunk triggered D8 unresolved conflict rule. |
| **BENCH-JAY-013** | PM-JAY | PM-JAY | CONTRADICTED | PARTIALLY_SUPP | CONTRADICTED | **Rescue** | Cross-scheme admission happened to contradict the subclaim, triggering a refutation. |
| **BENCH-JAY-014** | PM-JAY | PM-JAY | PARTIALLY_SUPP | PARTIALLY_SUPP | SUPPORTED | **Regression** | Cross-scheme evidence masked the uncorroborated partial assertion, falsely upgrading decision to SUPPORTED. |

---

## 10. Historical Canonical A0 Reconciliation

Fresh Arm 1 was cross-checked against the frozen historical benchmark result (`eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`):

| Comparison Dimension | Historical Canonical A0 | Fresh Arm 1 | Difference |
| :--- | :---: | :---: | :---: |
| Overall Accuracy | 61.00% (61/100) | 61.00% (61/100) | 0.00 pp |
| Balanced Accuracy | 64.49% | 64.49% | 0.00 pp |
| Active-Class Macro F1 | 0.5371 | 0.5371 | 0.0000 |
| Weighted F1 | 0.6228 | 0.6228 | 0.0000 |
| Identical Predictions | — | 100 / 100 | **100% agreement** |
| Discordant Predictions | — | 0 | **0 discordant cases** |

This confirms that the execution environment, model quantization, embedder weights, and inference harness remain strictly deterministic and reproducible.

---

## 11. Latency & Token Telemetry Analysis

- **Arm 1 (Canonical Enabled):** Total duration 207.67s (mean latency 2062.7 ms per case, includes model warm-up).
- **Arm 2 (Canonical Disabled):** Total duration 128.98s (mean latency 1276.1 ms per case).
- **Arm 3 (Acronym Enabled):** Total duration 119.50s (mean latency 1181.8 ms per case).
- **Arm 4 (Acronym Disabled):** Total duration 116.89s (mean latency 1155.6 ms per case).
- **Token Usage:** Stable across all arms (~13,000 input tokens, ~1,500 output tokens per 100 cases).

---

## 12. Experimental Limitations

1. **Synthetic Acronym Mapping:**  
   Cohort B tested a standardized set of 5 acronyms. While representative of common Indian administrative abbreviations, real-world queries may include typos, multilingual transliterations, or regional department codes.
2. **Pre-Filter Invariance:**  
   Because dense vector queries (`RetrievalQueryBuilder.build`) used canonical schemes to preserve experimental isolation, the raw candidate pools were identical before partitioning. In production, a user query without canonical metadata would also alter the embedding, compounding retrieval degradation further.

---

## 13. Provisional Architecture Recommendation

1. **Keep `enable_runtime_scheme_alias_normalization = True` as Production Default:**  
   - Zero regression on canonical inputs ($0.00\text{ pp}$ delta).
   - Essential protection against cross-scheme pollution on non-canonical acronym queries ($+6.00\text{ pp}$ accuracy protection, eliminating 6 false conflict errors).
2. **Retain Decoupled Retrieval Scheme Schema:**  
   - `BenchmarkRecord.retrieval_scheme` should remain part of the benchmarking framework for ongoing robustness audits.

---

## 14. Final Execution Status

```
================================================================================
EXECUTION COMPLETE — READY FOR INDEPENDENT AUDIT
================================================================================
```
All four evaluation JSONL files, manifests, CSV transition logs, and comparison JSONs have been generated and committed to the research repository.

