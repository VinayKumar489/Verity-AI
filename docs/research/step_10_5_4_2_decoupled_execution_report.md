# Verity AI — Phase 10.5.4.2: Memory-Efficient Decoupled Execution and Final K1 Evaluation Recovery

**Status:** COMPLETE (`100/100` CANONICAL DEV CASES EXECUTED, `0` FAILURES)  
**Phase:** 10.5.4.2  
**Date:** 2026-11-29  
**Final Authoritative Verdict:** `DECOUPLED EXECUTION SUCCESSFUL — CORPUS EXPANSION NOT BENEFICIAL`

---

## Executive Summary

Phase 10.5.4.2 successfully resolved the host RAM and CPU timeout blocker without purchasing additional RAM or modifying Windows system settings, completing the pending **100-case K1 DEV evaluation** over the expanded **C5** knowledge corpus (`1,274` chunks) via a scientifically equivalent **3-phase decoupled execution architecture**.

Key outcomes:
1. **Architectural Dependency Audit & 100% Equivalence (VERIFIED):**
   - Code-level inspection of `VerificationService.verify_answer()` proved that **C1 Claim Extraction (LLM)** and **C2 Claim Classification (LLM)** execute *before* **C3 Evidence Retrieval**, which uses the extracted atomic claims (`ExtractedClaim`). Therefore, naive 2-stage pre-LLM retrieval is not equivalent.
   - Implemented **3-Phase Exact Decoupled Execution** (`Phase 1: C1+C2` $\rightarrow$ `ollama stop` $\rightarrow$ `Phase 2: C3 Retrieval in isolated subprocess` $\rightarrow$ `OS process exit freeing 100% of PyTorch/FAISS RAM` $\rightarrow$ `Phase 3: C4 Matching + D1–D8 Verification`).
   - Deterministic equivalence testing (`--equivalence-test`) confirmed **100% exact prompt, retrieval, and D8 decision parity** with the monolithic pipeline, and **124 regression tests passed**.
2. **Runtime Recovery & Smoke Test (PASSED):**
   - With `ollama stop` + subprocess exit between phases and the authorized `480.0s` request timeout, peak Phase 3 RAM stabilized at `81.3%` (`2.93 GB` available, `0.99 GB` swap), and both synthetic smoke-test claims succeeded (`all_succeeded: true`).
3. **Full 100-Case K1 DEV Evaluation (COMPLETED — 0 FAILURES):**
   - All **100/100** canonical DEV cases executed cleanly (`0` execution failures, `0` timeouts) in isolated `cache/ollama_k1`.
4. **K0 vs K1 Evaluation Outcome (CORPUS EXPANSION NOT BENEFICIAL):**
   - **K0 (C4, 1,114 chunks):** Accuracy = **61.00%**, Balanced Accuracy = **64.49%**, Active Macro F1 = **0.5371**, Weighted F1 = **0.6228**, False `SUPPORTED` = **2** (1 on `CONTRADICTED`).
   - **K1 (C5, 1,274 chunks):** Accuracy = **55.00%** (-6.00%), Balanced Accuracy = **66.46%** (+1.97%), Active Macro F1 = **0.5178** (-0.0193), Weighted F1 = **0.5650**, False `SUPPORTED` = **2** (1 on `CONTRADICTED`).
   - **McNemar Test (K1 vs K0):** 52 both correct, 36 both incorrect, 9 regressions, 3 recoveries, paired difference = `-0.0600` (95% CI `[-0.1269, 0.0069]`), exact two-sided $p = 0.1460$.
   - **Scheme-Level Mechanism:** PMUY improved from **45.0% (9/20)** to **50.0% (10/20)** (false `SUPPORTED` dropped 1 $\rightarrow$ 0), and Balanced Accuracy rose `+1.97%`, but **AB PM-JAY dropped from 70.0% (14/20) to 40.0% (8/20)** because newly acquired general NHA/PIB documents (`PMJAY_PIB_UHC_NOTE` in 20 cases, `PMJAY_BE_IDENTIFICATION_2022` in 14 cases) displaced the specific `PMJAY_CABINET_2024` 70+ senior-citizen chunk in top-3 dense retrieval.

---

## 1. Authorized Protocol Deviation Disclosure

- **Timeout Adjustment:** Request timeout was increased from `240.0s` (historical K0/O1) to `480.0s` for K1 Phase 3 (`claim_matcher.match`) on CPU. During the synthetic smoke test, one `claim_matcher.match` call took `264s` (exceeding `240s`, succeeding under `480s`).
- **Comparability Note:** Because the timeout policy differs from historical K0 (`240s`), strict execution parity is not claimed; however, all generation parameters (checkpoint `qwen3:4b-instruct-2507-q4_K_M`, temperature `0.0`, top-3 evidence, prompts, D0–D8 logic, OPT-2/OPT-3 disabled) remained identical.

---

## 2. Quantitative K0 vs K1 vs O1 Comparison

| Arm | Accuracy | Balanced Acc | Active Macro Prec | Active Macro Rec | Active Macro F1 | Weighted F1 | MCC | Cohen's $\kappa$ | False SUP (on CON) | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **K0 (C4 Reference)** | 61.00% | 64.49% | 0.5392 | 0.6449 | 0.5371 | 0.6228 | 0.4814 | 0.4463 | 2 (1) | 0 |
| **O1 (C4 + OPT-2)** | **64.00%** | 65.53% | **0.5612** | 0.6553 | **0.5646** | **0.6578** | **0.5072** | **0.4780** | 2 (1) | 0 |
| **K1 (C5 Decoupled)** | 55.00% | **66.46%** | 0.5404 | **0.6646** | 0.5178 | 0.5650 | 0.4400 | 0.3950 | 2 (1) | 0 |

### 2.1 Scheme-Wise Accuracy (K0 vs K1)

| Scheme | K0 (C4) | K1 (C5) | Delta |
|---|---:|---:|---:|
| **PM-KISAN** | 70.0% (14/20) | 70.0% (14/20) | 0.0% |
| **National Scholarship Portal - CSSS** | 65.0% (13/20) | 65.0% (13/20) | 0.0% |
| **PM Awas Yojana Urban** | 55.0% (11/20) | 50.0% (10/20) | -5.0% |
| **PM Ujjwala Yojana** | 45.0% (9/20) | **50.0% (10/20)** | **+5.0%** |
| **Ayushman Bharat PM-JAY** | **70.0% (14/20)** | 40.0% (8/20) | **-30.0%** |

### 2.2 Remaining Gap to Aspirational 90%+ Targets (from K1)
- Accuracy: `35.00` percentage points (`55.00%` vs `90.00%`).
- Balanced Accuracy: `23.54` percentage points (`66.46%` vs `90.00%`).
- Active Macro F1: `0.3822` (`0.5178` vs `0.9000`).

---

## 3. Deliverables & Frozen Integrity

All 6 frozen historical reference artifacts and C5 corpus hashes passed SHA-256 verification (`all_frozen_references_preserved: true`, `c5_corpus_preserved: true`, `zero_test_split_access: true`). All 10 deliverables are verified in `docs/research/` and `research/reports/`.

---

## 4. Recommended Next Action & Final Verdict

- **Recommended Next Action:** **Retain the existing frozen C4 reference (`O0` / `O1`)** rather than promoting C5, and proceed toward final evaluation (or controlled validation of `O1` if authorized), as C5 corpus expansion degraded top-3 dense retrieval precision on PM-JAY and failed the prospective accuracy and active macro F1 screening gates.
- **Final Verdict:** `DECOUPLED EXECUTION SUCCESSFUL — CORPUS EXPANSION NOT BENEFICIAL`
