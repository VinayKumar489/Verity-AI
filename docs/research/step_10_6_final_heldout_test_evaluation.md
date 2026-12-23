# Verity AI — Phase 10.6: Final Held-Out TEST Evaluation and Research Results Closure

**Status:** COMPLETE (`700/700` TEST EVALUATION RECORDS, `0` FAILURES)  
**Phase:** 10.6  
**Date:** 2026-11-30  
**Final Verdict:** `FINAL HELD-OUT TEST EVALUATION COMPLETE WITH DOCUMENTED LIMITATIONS`

---

## Executive Summary

Phase 10.6 executed the final, locked seven-system held-out TEST evaluation (`B1`–`B7`) across all **100 reserved canonical TEST claims** (`700` total prediction records, `0` execution failures, `0` timeouts under the prospectively frozen common `480.0s` timeout policy).

Key outcomes:
1. **TEST Dataset Integrity & Leakage Audit (VERIFIED CLEAN):**
   - `100` TEST claims covering **all six** verdict classes (`SUPPORTED`: 47, `CONTRADICTED`: 27, `INSUFFICIENT_EVIDENCE`: 11, `PARTIALLY_SUPPORTED`: 6, `CONFLICTING_EVIDENCE`: 5, `TEMPORALLY_UNDETERMINED`: 4) across all 5 welfare schemes.
   - Zero DEV/TEST claim leakage: `0` exact duplicates, `0` normalized duplicates, `0` near-duplicates (TF-IDF cosine $\ge 0.85$; max cosine = `0.7358`).
2. **Seven-System Held-Out TEST Performance ($N=100$ per system):**
   - **B3 (TF-IDF + Random Forest):** **56.0%** accuracy, **35.29%** balanced accuracy, **0.3496** active macro F1, **0.5186** weighted F1, **23** false `SUPPORTED` (`15` on `CONTRADICTED`).
   - **B1 (TF-IDF + Logistic Regression):** **55.0%** accuracy, **33.30%** balanced accuracy, **0.3307** active macro F1, **0.5179** weighted F1, **21** false `SUPPORTED` (`11` on `CONTRADICTED`).
   - **B4 (TF-IDF + Linear SVM):** **54.0%** accuracy, **32.80%** balanced accuracy, **0.3295** active macro F1, **0.4945** weighted F1, **27** false `SUPPORTED` (`16` on `CONTRADICTED`).
   - **B2 (TF-IDF + Decision Tree):** **51.0%** accuracy, **30.95%** balanced accuracy, **0.2888** active macro F1, **0.4470** weighted F1, **30** false `SUPPORTED` (`19` on `CONTRADICTED`).
   - **B6 (Corrected Standard Dense RAG, C4):** **40.0%** accuracy, **28.88%** balanced accuracy, **0.2493** active macro F1, **0.4198** weighted F1, **4** false `SUPPORTED` (`0` on `CONTRADICTED`).
   - **B7 (Frozen Verity AI C4, `O0`):** **33.0%** accuracy, **31.37%** balanced accuracy, **0.2622** active macro F1, **0.3307** weighted F1, **2** false `SUPPORTED` (`2` on `CONTRADICTED`).
   - **B5 (Standalone Qwen3-4B):** **27.0%** accuracy, **16.14%** balanced accuracy, **0.0922** active macro F1, **0.1657** weighted F1, **0** false `SUPPORTED` (`0` on `CONTRADICTED`).
3. **Statistical Findings:**
   - **P1 (B7 vs B5):** `+6.0%` accuracy (`20` B7-only, `14` B5-only, 95% CI `[-5.37%, +17.37%]`, exact McNemar $p = 0.3915$, non-significant).
   - **P2 (B7 vs B6):** `-7.0%` accuracy (`16` B7-only, `23` B6-only, 95% CI `[-19.16%, +5.16%]`, exact McNemar $p = 0.3368$, non-significant).
   - **Secondary (B7 vs B1–B4, BH-FDR):** B1–B4 significantly outperformed B7 in raw TEST accuracy (BH-adjusted $p = 0.0064$ to $0.0222$), driven by class-prior alignment (`SUPPORTED` = 47%, `CONTRADICTED` = 27%), while incurring **21–30 false `SUPPORTED` errors** (`11–19` on `CONTRADICTED`) vs **2** for B7.
4. **DEV vs TEST Generalization & Safety Profile:**
   - B7 dropped from `61.0%` (DEV) to `33.0%` (TEST) (`-28.0%`) because TEST includes `CONFLICTING_EVIDENCE` (5) and `TEMPORALLY_UNDETERMINED` (4) plus harder multi-condition claims, while B7 maintained the strictest false-affirmation control among retrieval/ML systems (**2** false `SUPPORTED` vs **21–30** for B1–B4 and **4** for B6).
   - Desired `90%+` targets were **not achieved** (gaps from B7 TEST: `57.0` pts accuracy, `58.63` pts balanced accuracy, `0.6378` active macro F1).

---

## 1. Seven-System Comparative TEST Metrics ($N=100$ per system)

| System | Accuracy | Balanced Acc | Active Macro Prec | Active Macro Rec | Active Macro F1 | Weighted F1 | MCC | Cohen's $\kappa$ | False SUP (on CON) | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B1 (LogReg)** | 55.0% | 33.30% | 0.3547 | 0.3330 | 0.3307 | 0.5179 | 0.2512 | 0.2400 | 21 (11) | 0 |
| **B2 (DecTree)** | 51.0% | 30.95% | 0.2738 | 0.3095 | 0.2888 | 0.4470 | 0.2054 | 0.1943 | 30 (19) | 0 |
| **B3 (RandForest)** | **56.0%** | **35.29%** | **0.4227** | **0.3529** | **0.3496** | **0.5186** | **0.2809** | **0.2720** | 23 (15) | 0 |
| **B4 (LinearSVM)** | 54.0% | 32.80% | 0.3418 | 0.3280 | 0.3295 | 0.4945 | 0.2464 | 0.2337 | 27 (16) | 0 |
| **B5 (Qwen3-4B)** | 27.0% | 16.14% | 0.1306 | 0.1614 | 0.0922 | 0.1657 | 0.1300 | 0.0568 | **0 (0)** | 0 |
| **B6 (Std RAG C4)** | 40.0% | 28.88% | 0.2869 | 0.2888 | 0.2493 | 0.4198 | 0.1905 | 0.1694 | 4 (0) | 0 |
| **B7 (Verity C4)** | 33.0% | 31.37% | 0.3125 | 0.3137 | 0.2622 | 0.3307 | 0.1753 | 0.1456 | **2 (2)** | 0 |

---

## 2. Protocol Disclosures & Limitations

1. **Timeout Policy Difference:** Final TEST used the prospectively frozen common `480.0s` timeout across `B5`, `B6`, and `B7` for CPU parity on `Intel Core i5-1235U / 15.68 GB RAM`, whereas historical DEV (`O0`/`B5`/`B6`) used `240.0s`.
2. **Traditional ML DEV vs TEST:** DEV metrics for `B1`–`B4` were pooled out-of-fold estimates, whereas TEST predictions used models fitted once on all `100` canonical DEV claims.
3. **Decoupled Execution:** `B6` and `B7` separated retrieval and generation into independent process lifetimes to prevent RAM exhaustion, preserving exact prompt/retrieval equivalence.
4. **Frozen Integrity:** All 6 frozen historical reference hashes verified bit-for-bit (`all_frozen_references_preserved: true`). All 19 Phase 10.6 deliverables are preserved in `docs/research/` and `research/reports/`.

---

## 3. Recommended Next Phase

Proceed to **Phase 10.7 — Comprehensive Research Evaluation and Publication Visualization Package** in `research/Verity_AI_Research_Evaluation/`.
