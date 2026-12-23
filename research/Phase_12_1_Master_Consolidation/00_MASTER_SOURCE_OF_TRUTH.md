# Verity AI — Master Source of Truth (Phase 12.1)

**Generated:** 2026-12-22  
**Status:** Authoritative Consolidated Reference for Phase 12 Academic Deliverables  
**Canonical Verification Profile:** `O0` (`ecc66bcea2705ef7`)  
**Frozen Corpus:** C4 (`19` registered sources, `14` indexed documents, `1,114` chunks, `384`-dim `intfloat/multilingual-e5-small`, FAISS `IndexFlatIP`)

## 1. Project Identity
- **Application Name:** Verity AI
- **Research Domain:** Evidence-grounded, temporally aware automated fact verification and policy question answering for Indian government welfare schemes.
- **Schemes Covered (5):** `PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban` (`PMAY-U`), `PM Ujjwala Yojana` (`PMUY`), and `National Scholarship Portal - CSSS` (`PM-USP CSSS`).
- **Evaluation Benchmark:** `N=100` DEV (`4` gold classes) and `N=100` held-out TEST (`6` gold classes; `20` claims per scheme). Separate from the `1,114`-chunk retrieval corpus.

## 2. Authoritative Seven-System Experimental Results

| System | DEV Acc | DEV BalAcc | DEV Macro F1 | DEV W-F1 | DEV False SUP | TEST Acc | TEST BalAcc | TEST Macro F1 | TEST W-F1 | TEST False SUP | TEST False SUP on CON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 Logistic Regression | 0.58 | 0.4508 | 0.4568 | 0.5643 | 19 | 0.55 | 0.3330 | 0.3307 | 0.5179 | 21 | 11 |
| B2 Decision Tree | 0.42 | 0.3905 | 0.3505 | 0.4295 | 10 | 0.51 | 0.3095 | 0.2888 | 0.4470 | 30 | 19 |
| B3 Random Forest | 0.61 | 0.4138 | 0.4460 | 0.5846 | 24 | 0.56 | 0.3529 | 0.3496 | 0.5186 | 23 | 15 |
| B4 Linear SVM | 0.62 | 0.4694 | 0.4756 | 0.5962 | 20 | 0.54 | 0.3280 | 0.3295 | 0.4945 | 27 | 16 |
| B5 Standalone Qwen3-4B | 0.37 | 0.3484 | 0.2261 | 0.2872 | 0 | 0.27 | 0.1614 | 0.0922 | 0.1657 | 0 | 0 |
| B6 Corrected Standard RAG | 0.57 | 0.4897 | 0.5064 | 0.6525 | 0 | 0.40 | 0.2888 | 0.2493 | 0.4198 | 4 | 0 |
| B7 Verity AI C4 (O0) | 0.61 | 0.6449 | 0.5371 | 0.6228 | 2 | 0.33 | 0.3137 | 0.2622 | 0.3307 | 2 | 2 |

*Sources: `research/Verity_AI_Research_Evaluation/AUTHORITATIVE_DEV_METRICS.csv` and `AUTHORITATIVE_TEST_METRICS.csv`.*

## 3. Primary Statistical Comparisons (Held-Out TEST, N=100)
- **P1 (`B7` vs `B5`):** `+6.0%` (`20` B7-only, `14` B5-only, exact two-sided McNemar `p = 0.3915`; Newcombe Method 10 95% CI `[-0.0536, 0.1715]`; Wald 95% CI `[-0.0537, 0.1737]`). Not statistically significant.
- **P2 (`B7` vs `B6`):** `-7.0%` (`16` B7-only, `23` B6-only, exact two-sided McNemar `p = 0.3368`; Newcombe Method 10 95% CI `[-0.1883, 0.0513]`; Wald 95% CI `[-0.1916, 0.0516]`). Not statistically significant.
- **Secondary BH-FDR (`B7` vs `B1–B4`):** All four traditional ML baselines outperformed `B7` on raw TEST accuracy (`-18%` to `-23%`, BH-adjusted `p <= 0.0222`), while producing `21–30` false `SUPPORTED` errors vs `2` for `B7`.

## 4. Architecture & Final Application (Through Phase 11.7.6)
- **Verification Pipeline (`O0`):** `C1` extraction → `C2` classification → `C3` dense FAISS top-3 retrieval (`scheme`-isolated) → `C4` compact evidence matching (`qwen3:4b-instruct-2507-q4_K_M`, `compact_schema=true`) → `D0–D8` (NLI `cross-encoder/nli-deberta-v3-small`, numerical/temporal validation, contradiction detection, source reliability, provenance, synthesis, final decision aggregation).
- **Hybrid AI Assistant (Post-Benchmark Application Feature):** Default `ollama` (`qwen3:4b-instruct-2507-q4_K_M`, offline) + selectable experimental `gemini` (`gemini-2.5-flash`, structured JSON output, prompt `v11.7.6`, PII pre-cloud guard, policy version overlay). **Gemini is NOT part of the evaluated `O0` benchmark.**
- **Background Verification Jobs:** Durable HTTP `202 Accepted` jobs (`POST /api/v1/verify/jobs`), single-worker lock, duplicate prevention, frontend `localStorage` recovery, PostgreSQL persistence.
- **Validation:** `207/207` backend/assistant/job pytest checks passing; `npx tsc --noEmit` & `pnpm build` (`Next.js 16.4.6 Turbopack`) passing; `6/6` frozen reference artifact SHA-256 hashes intact (`all_frozen_ok = true`).

## 5. Key Supporting Files
- `01_MASTER_PROJECT_OVERVIEW.md` · `02_MASTER_RESEARCH_METHODOLOGY.md` · `03_MASTER_TECHNICAL_ARCHITECTURE.md` · `05_MASTER_DATASET_AND_CORPUS.md` · `06_MASTER_EXPERIMENTAL_RESULTS.csv` · `08_MASTER_STATISTICAL_ANALYSIS.md` · `09_MASTER_EXPERIMENT_HISTORY.md` · `11_MASTER_APPLICATION_VALIDATION.md` · `12_MASTER_HYBRID_AI_ASSISTANT.md` · `13_MASTER_RESEARCH_CONTRIBUTIONS.md` · `14_MASTER_LIMITATIONS_AND_FUTURE_SCOPE.md` · `20_MASTER_DISCREPANCY_REGISTER.md` · `23_MASTER_INTEGRITY_MANIFEST.json`.
