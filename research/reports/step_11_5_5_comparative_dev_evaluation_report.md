# Verity AI — Phase 11.5.5 Controlled Comparative DEV Evaluation Report

**Executive Verdict:** `PARTIAL IMPROVEMENT — OPTIMIZED PROFILE NOT PROMOTED`

## 1. Fresh End-to-End L5 Latency Validation (Isolated Empty Cache, `cache_hit=False`)
- `SMOKE-11-5-3-CASE1` (cold start + model load): `CONTRADICTED` (expected `CONTRADICTED`), **127.23s**, `3` LLM calls (`1` C4 call; fast path `[True, False]`).
- `SMOKE-11-5-3-CASE2` (warm model, fresh input): `SUPPORTED` (expected `SUPPORTED`), **23.36s**, `2` LLM calls (`0` C4 calls; fast path `[True]`).
- `FRESH-L5-CASE3-CONDITIONAL` (warm model, fresh input): `CONTRADICTED`, **57.19s**, `3` LLM calls (`1` C4 call; fast path `[False]`).

## 2. 100-Case DEV Comparative Metrics
| System | Completed | Accuracy | Balanced Acc | Active Macro F1 | Weighted F1 | MCC | Kappa | False SUP (on C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| O0 (Frozen C4) | 100/100 | 61.00% | 64.49% | 0.5371 | 0.6228 | 0.4814 | 0.4463 | 2 (1) |
| L4 (Ultra-Compact) | 90/100 | 54.00% | 52.46% | 0.4725 | 0.5806 | 0.3960 | 0.3660 | 2 (1) |
| L5 (UC + Fast Path) | 90/100 | 54.00% | 52.46% | 0.4725 | 0.5806 | 0.3960 | 0.3660 | 2 (1) |

## 3. Statistical Comparisons (DEV-Only Exploratory)
- **L4 vs O0:** -7.0 pp (rescues=0, regressions=7), exact McNemar `p = 0.0156`, Newcombe 95% CI `[-11.89, -2.02] pp`.
- **L5 vs O0:** -7.0 pp (rescues=0, regressions=7), exact McNemar `p = 0.0156`, Newcombe 95% CI `[-11.89, -2.02] pp`.
- **L5 vs L4:** +0.0 pp (rescues=0, regressions=0), exact McNemar `p = 1.0000`, 100% prediction agreement (`100.0%`).

## 4. Failed Cases in L4 & L5 (`MATCHER_FAILED`)
10 cases failed due to `InvalidConfidenceError: Confidence 2.0` in ultra-compact C4: `BENCH-CSS-008, BENCH-PMA-002, BENCH-PMA-005, BENCH-PMA-014, BENCH-PMK-004, BENCH-PMK-009, BENCH-PMK-012, BENCH-PMK-013, BENCH-PMU-009, BENCH-PMU-010`.
