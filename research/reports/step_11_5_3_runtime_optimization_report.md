# Step 11.5.3 — Runtime Optimization & Controlled Live Validation Report

## Verdict

**`LIVE CORRECTNESS VALIDATED — FURTHER RUNTIME OPTIMIZATION REQUIRED`**

## 1. Controlled Live Smoke Test Results (Zero Cache Hits, Fresh Isolated Caches)

| Profile | Case | Expected | Actual | Claims | LLM Calls | Prompt / Output Tokens | Wall Clock | RAM After |
|---|---|---|---|---:|---:|---:|---:|---:|
| **L2 (`C4-Revised`, top-3, compact)** | Case 1 (`Rs. 12,000/yr`) | `CONTRADICTED` | **`CONTRADICTED`** | 2 | 4 | `3,903 / 1,043` | `388.52s` | `1.68 GB` |
| **L2 (`C4-Revised`, top-3, compact)** | Case 2 (`Rs. 6,000/yr`) | `SUPPORTED` | **`SUPPORTED`** | 1 | 3 | `2,423 / 571` | `176.45s` | `2.16 GB` |
| **L1 (`C4-Compact`, top-3, compact)** | Case 1 (`Rs. 12,000/yr`) | `CONTRADICTED` | **`CONTRADICTED`** | 1 | 3 | `2,438 / 558` | `182.73s` | `0.82 GB` |
| **L1 (`C4-Compact`, top-3, compact)** | Case 2 (`Rs. 6,000/yr`) | `SUPPORTED` | **`SUPPORTED`** | 1 | 3 | `2,390 / 562` | `154.73s` | `0.91 GB` |

*Descriptive Historical Reference (`L0`, 5 passages, `compact_schema=False`, 2 claims): `PARTIALLY_SUPPORTED` in `626.05s` (`27d76238-b112-4226-94cc-000a7f68027a`).*

## 2. Key Bottleneck & Optimization Findings

- **Did `top-3` + `compact_schema=True` reduce latency?** Yes: `L2` Case 1 (`388.52s`, 2 claims) was **37.9% faster** than descriptive `L0` (`626.05s`, 2 claims), and single-claim runs (`L1` Case 1/2, `L2` Case 2) ran in `154.73s–182.73s`.
- **Was the `<120s` immediate target achieved?** **No.** Even with `top-3` and `compact_schema=True`, `C4_match` still generated **`430–462` output tokens per claim** (`124s–164s` per claim at `~3.8–4.5 tok/s` on CPU-only `qwen3:4b-instruct-2507-q4_K_M`), accounting for **74%–83% of total wall-clock latency**.
- **Fingerprint Reconciliation:** Reconciled `ecc66bcea2705ef7` (`O0` historical reference) vs `ffc12d38dd85e341` (Phase 11.5.2): when `LLM_PROVIDER=ollama` is set, `L1` produces `ecc66bcea2705ef7` byte-for-byte; `ffc12d38dd85e341` occurred because Phase 11.5.2 ran without `LLM_PROVIDER=ollama` (defaulting to `groq`).
- **Diagnostic Chart:** [fig_11_5_3_stage_latency.png](file:///d:/Verity%20AI/research/reports/figures_step_11_5_3/fig_11_5_3_stage_latency.png) (stored separately from the frozen Phase 10.7 package).
