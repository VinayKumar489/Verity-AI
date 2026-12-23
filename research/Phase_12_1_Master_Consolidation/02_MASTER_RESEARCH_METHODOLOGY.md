# 02 — Master Research Methodology

## 1. Comparative Experimental Design
- **Seven Systems (`B1–B7`):**
  - `B1`: TF-IDF + Logistic Regression (`claim_text` only)
  - `B2`: TF-IDF + Decision Tree (`claim_text` only)
  - `B3`: TF-IDF + Random Forest (`claim_text` only)
  - `B4`: TF-IDF + Linear SVM (`claim_text` only)
  - `B5`: Standalone `qwen3:4b-instruct-2507-q4_K_M` (no retrieval)
  - `B6`: Corrected Standard Dense RAG (`1,114`-chunk FAISS C4, top-3, `qwen3:4b`)
  - `B7`: Proposed Verity AI C4 (`O0`, `ecc66bcea2705ef7`, `C1–C4`, `D0–D8`)
- **Splits & Protocols:**
  - `DEV` (`N=100`, 4 active gold classes; pooled OOF for `B1–B4`; `240s` historical LLM timeout).
  - `TEST` (`N=100`, 6 active gold classes, 20 per scheme; full-DEV fit for `B1–B4`; `480s` LLM timeout; zero tuning on TEST).
- **Statistical Testing:** Exact two-sided McNemar tests, Paired Newcombe Method 10 95% CIs (reconciled in Phase 10.7 over Phase 10.6 Wald CIs), and Benjamini–Hochberg FDR correction for secondary `B7` vs `B1–B4` comparisons.
- **Metric Definitions:** Accuracy, Balanced Accuracy (macro recall across active gold classes), Active Macro Precision/Recall/F1, Fixed 6-Class Macro F1, Weighted F1, MCC, Cohen's Kappa, False `SUPPORTED` (total and on `CONTRADICTED`), ROC-AUC/AP (4-class `N=91` subset for `B1–B4` only).
