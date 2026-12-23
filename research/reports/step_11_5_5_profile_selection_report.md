# Verity AI — Phase 11.5.5 Profile Selection Report

**Final Verdict:** `PARTIAL IMPROVEMENT — OPTIMIZED PROFILE NOT PROMOTED`

## Gate Evaluation (Prespecified Screening Criteria)
| Gate | Required | O0 (Ref) | L4 | L5 | Status |
|---|---|---:|---:|---:|---|
| Execution Completion | 100/100 | 100/100 | 90/100 | 90/100 | FAIL |
| Accuracy | >= 61.00% | 61.00% | 54.00% | 54.00% | FAIL |
| Balanced Accuracy | >= 64.49% | 64.49% | 52.46% | 52.46% | FAIL |
| Active Macro F1 | >= 0.5371 | 0.5371 | 0.4725 | 0.4725 | FAIL |
| Weighted F1 | >= 0.6228 | 0.6228 | 0.5806 | 0.5806 | FAIL |
| Total False SUPPORTED | <= 2 | 2 | 2 | 2 | PASS |
| False SUPPORTED on CONTRADICTED | <= 1 | 1 | 1 | 1 | PASS |
| New False SUPPORTED (L5 vs L4) | 0 | N/A | N/A | 0 | PASS |

## Root Cause & Decision
- **Why L4 & L5 missed completion/accuracy gates:** Ultra-compact C4 JSON (`{"m":[{"i":idx,"r":...,"c":conf}]}`) caused Qwen3-4B to output `confidence=2.0` (outside `[0.0, 1.0]`) on 10/100 DEV cases (`MATCHER_FAILED`), reducing completed coverage from 100/100 to 90/100 and accuracy from 61.00% to 54.00% (`p = 0.0156`, 95% CI `[-11.89, -2.02] pp`).
- **Fast-Path (L5) Safety & Latency Success:** L5 activated on 25/174 claims (19/100 cases) with **0 regressions** vs L4 (identical 54.00% accuracy, 2 false SUPPORTED, 1 on CONTRADICTED), and achieved **23.36s** measured fresh warm end-to-end latency on simple monetary claims.
- **Selected Production Profile:** Retain **`O0` (Original frozen C4)** as the primary validated configuration. Do **not** promote `L4` or `L5` without fixing ultra-compact `c` clamping/schema or pairing fast path with standard compact C4 (`L2`).
