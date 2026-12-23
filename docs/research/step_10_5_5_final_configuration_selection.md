# Verity AI — Phase 10.5.5: Final Configuration Selection

**Status:** FROZEN & SELECTED  
**Phase:** 10.5.5  
**Date:** 2026-11-29  
**Selected Final Primary Configuration:** **O0 — Original Frozen Verity AI C4 Reference (`B7`)**

---

## 1. Distinction of Experimental Configurations

To preserve scientific rigor and prevent retrospective threshold shifting, Phase 10.5.5 explicitly distinguishes:

| Role | Configuration | Accuracy | Balanced Acc | Active Macro F1 | Weighted F1 | False SUP (on CON) | Promotion Gate Status |
|---|---|---:|---:|---:|---:|---:|---|
| **Original Frozen Reference** | **O0 / K0 (C4)** | 61.00% | 64.49% | 0.5371 | 0.6228 | 2 (1) | Frozen Baseline |
| **Best Observed Exploratory Candidate** | **O1 (C4 + OPT-2)** | **64.00%** | 65.53% | **0.5646** | **0.6578** | 2 (1) | Failed 67% BalAcc Gate ($p=0.3750$) |
| **Rejected Hybrid Retrieval Candidate** | **O2 (C4 + OPT-3)** | 49.00% | 57.81% | 0.4562 | 0.5411 | 1 (0) | Statistically Significant Regression ($p=0.0042$) |
| **Rejected Combined Candidate** | **O3 (C4 + OPT-2+3)** | 52.00% | 59.20% | 0.4898 | 0.5776 | 1 (0) | Regression ($p=0.0636$) |
| **Rejected Corpus Expansion Candidate** | **K1 (C5, 1,274 chunks)** | 55.00% | **66.46%** | 0.5178 | 0.5650 | 2 (1) | Failed Accuracy & Macro F1 Gates ($p=0.1460$) |
| **Selected Final Primary System** | **O0 / B7 (Frozen C4)** | **61.00%** | **64.49%** | **0.5371** | **0.6228** | **2 (1)** | **SELECTED FOR PHASE 10.6 TEST** |

---

## 2. Rationale for Selecting O0 (Frozen C4) Over O1 and K1

1. **Preservation of Predefined Promotion Criteria:** The predefined Phase 10.5.1/10.5.2 promotion gate required `balanced_accuracy >= 67.00%`. O1 achieved `65.53%` (`+1.04` pts over O0, McNemar $p = 0.3750$, not statistically significant at $N=100$). Thresholds are not lowered retrospectively to promote O1; O1 is retained strictly as an exploratory candidate.
2. **Rejection of K1 (C5 Corpus):** Although C5 expanded official document coverage (`1,114` $\rightarrow$ `1,274` chunks, PM-JAY `9` $\rightarrow$ `150`, PMUY `70` $\rightarrow$ `89`) and raised Balanced Accuracy to `66.46%`, overall accuracy dropped `-6.00%` (`61.00%` $\rightarrow$ `55.00%`) and Active Macro F1 dropped `-0.0193` (`0.5371` $\rightarrow$ `0.5178`), failing the prospective screening gates. Specifically, AB PM-JAY dropped from `70.0%` (`14/20`) to `40.0%` (`8/20`) due to retrieval displacement of `PMJAY_CABINET_2024` by general NHA/PIB documents. C5 is preserved as completed corpus-expansion research, not the primary corpus.
3. **Final Primary System Specification (`O0 / B7`):**
   - **Generation Model:** `qwen3:4b-instruct-2507-q4_K_M` (ID `0edcdef34593`, `OLLAMA_MODELS=D:\AI_Models\Ollama`, temperature `0.0`).
   - **Embedding Model & Corpus:** `intfloat/multilingual-e5-small` (384-d) over frozen **C4** (`1,114` chunks, `14` indexed documents, `19` registered sources).
   - **Retrieval & Verification:** Dense FAISS top-3 (`OPT-3` disabled), `compact_schema=True`, D0–D8 enabled (`enable_exclusion_precedence`, `enable_temporal_retrieval_filtering`, `enable_scheme_isolation`, `enable_phase_aware_contradiction_handling`, `enable_runtime_scheme_alias_normalization`, `enable_runtime_canonical_metadata_fallback`), `OPT-2` disabled.

---

## 3. Dataset Expansion Decision

Construction of the proposed 500-claim independent `TRAIN` dataset (`step_10_5_4_train_500_dataset_specification.json`) is **deferred as future work**. Adding labeled claims does not directly improve the frozen `qwen3:4b-instruct-2507-q4_K_M` weights without a separate supervised fine-tuning procedure, which is outside Phase 10.5/10.6 scope.
