# Verity AI — Phase 10.5.4.1: Runtime Resource Optimization and Pending K1 Evaluation Resumption

**Status:** STAGED SMOKE TEST HALTED AT STAGE C (`claim_matcher.match` 240s TIMEOUT)  
**Phase:** 10.5.4.1  
**Date:** 2026-11-28  
**Final Authoritative Verdict:** `RUNTIME BLOCKER PERSISTS — HARDWARE LIMITATION`

---

## Executive Summary

Phase 10.5.4.1 attempted to resolve the runtime memory and timeout blocker observed in Phase 10.5.4 and resume the pending 100-case **K1** DEV evaluation over the completed **C5** knowledge corpus (`1,274` chunks).

Following strict protocol:
1. **C4 & C5 Integrity Preserved (100%):** All 6 frozen historical reference artifacts and the C5 vector store (`data/vector_store_c5/faiss.index`, `chunks.json`) passed SHA-256 verification before and after execution. Zero TEST access occurred.
2. **Script & Cache Inspection:** Inspected `scripts/run_step_10_5_4_k1_eval.py`, fixed the `VerifyResponse.claims` attribute reference, added safe `resume=True` checkpointing, and verified `cache/ollama_k1` was completely empty (0 files).
3. **Staged Synthetic Smoke Tests (Stages A–D):**
   - **Stage A (Ollama Availability):** Completed in `0.04s` (`2.10 GB` RAM available).
   - **Stage B (C5 Retrieval):** **PASSED** in `34.61s`. Loaded `1,274` C5 chunks and `intfloat/multilingual-e5-small` (`python.exe` RSS = `1,254.7 MB`), retrieving `['PMJAY_PIB_UHC_NOTE', 'PMJAY_CABINET_2024', 'PMJAY_CABINET_2024']` with strict scheme isolation (`true`). Available RAM dropped from `2.08 GB` to `1.38 GB` (`91.2%` used).
   - **Stage C (`claim_matcher.match` Diagnostic):** **FAILED** in `242.25s` (`Ollama API call timed out (240.0s timeout)`). During execution, `llama-server.exe` (`3,017.7 MB`) + `python.exe` (`1,254.7 MB`) + OS/IDE processes consumed `14.41 GB / 15.68 GB` (**91.9% RAM**, `1.27 GB` available, `1.70 GB` swap used, **99.4% CPU**).
   - **Stage D (Full Pipeline):** Safely **SKIPPED** per Section 5 (*"If the smoke tests fail, stop before starting the full DEV run"*).

---

## 1. Root Cause Analysis of Persistent Runtime Blocker

Earlier analysis hypothesized that `ollama app.exe` (desktop GUI) was holding duplicate memory. Direct process inspection in Phase 10.5.4.1 proved that `ollama app.exe` (`24.4 MB`) and `ollama.exe` (`25.1 MB`) were lightweight, while the actual memory and compute bottleneck is:
1. **Concurrent Model Footprint:** `llama-server.exe` (`3,017.7 MB` for `qwen3:4b-instruct-2507-q4_K_M`) + `python.exe` (`1,254.7 MB` for `intfloat/multilingual-e5-small` + FAISS) require `~4.27 GB` of active working RAM alongside Windows OS and IDE processes (`~10.1 GB`), leaving only `1.27 GB` free and forcing `1.70 GB` into Windows swap.
2. **CPU-Only Inference Speed on Multi-Passage Prompts:** On the Intel Core i5-1235U (CPU-only backend), the `claim_matcher.match` prompt (combining claim + 3 retrieved C5 passages + structured JSON schema) saturated CPU at `99.4%` and exceeded the `240.0s` timeout.

---

## 2. Reconciled Reference Performance (K0 / O0–O3)

| Arm | Accuracy | Balanced Acc | Active Macro F1 | Weighted F1 | False SUP | False SUP on CON | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **O0 (K0 Reference)** | 61.00% | 64.49% | 0.5371 | 0.6228 | 2 | 1 | COMPLETED |
| **O1 (C4 + OPT-2)** | 64.00% | 65.53% | 0.5646 | 0.6578 | 2 | 1 | COMPLETED |
| **O2 (C4 + OPT-3)** | 49.00% | 57.81% | 0.4562 | 0.5411 | 1 | 0 | COMPLETED |
| **O3 (Combined)** | 52.00% | 59.20% | 0.4898 | 0.5776 | 1 | 0 | COMPLETED |
| **K1 (C5 Corpus)** | N/A | N/A | N/A | N/A | N/A | N/A | **ABORTED AT STAGE C** |

---

## 3. Practical Alternatives & Recommended Next Action

Because the hardware limitation is a physical 15.68 GB RAM + CPU-only inference bottleneck on `claim_matcher.match` (>240s per call), repeatedly re-running failed 100-case CPU evaluations is not productive. Practical alternatives for user authorization:
1. **Recommended Immediate Action (Minimal-Overhead CPU Run):** Pre-compute and save all C5 retrieval results (`retrieved_evidence`) in a **Retrieval-Only** pass first (using `python.exe` + `multilingual-e5-small` while Ollama is stopped, freeing `3.0 GB`), then unload the embedder (`~1.25 GB` freed) and run Ollama inference in a **Generation-Only** pass with all non-essential desktop apps closed, OR request authorization to increase `ollama.timeout` from `240.0s` to `480.0s` (with explicit documentation of timeout parity).
2. **Alternative:** Execute K1 on a GPU-accelerated host or retain the frozen C4 reference (`O0` / `O1`) and proceed toward final evaluation.

---

## 4. Final Authoritative Verdict

$$\mathbf{RUNTIME\; BLOCKER\; PERSISTS\; —\; HARDWARE\; LIMITATION}$$

