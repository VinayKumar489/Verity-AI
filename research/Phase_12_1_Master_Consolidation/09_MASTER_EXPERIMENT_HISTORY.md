# 09 — Master Experiment History

## 1. Primary Historical Benchmarks (Separate Categories)
- **Ablation Closure (Phase 9 / 10.1, DEV N=100):** `A0` `61%`, `A1` temporal disabled `56%`, `A2` scheme isolation disabled `55%`, `A3` phase-aware contradiction disabled `56%`, `A4.1` alias norm disabled under acronym stress `55%`, `A4.2` fallback disabled under metadata-loss stress `61%` (411 statuses restored).
- **Comparative Benchmark (Phase 10.3 / 10.4.1 / 10.6):** `B1–B7` evaluated on `DEV` (`N=100`) and held-out `TEST` (`N=100`). Note: defective initial `B6` (empty FAISS index, `9%`) was preserved as audit history and replaced by corrected `B6` (`57%` DEV, `40%` TEST).

## 2. Exploratory DEV Optimization & Corpus Expansion (Phase 10.5.2–10.5.5, N=100)
| Config | Description | DEV Acc | BalAcc | Active Macro F1 | W-F1 | False SUP | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| `O0 / K0` | Canonical frozen C4 | `0.61` | `0.6449` | `0.5371` | `0.6228` | 2 | **SELECTED PRIMARY** |
| `O1` | C4 + OPT-2 (evidence-grounded contradiction) | `0.64` | `0.6553` | `0.5646` | `0.6578` | 2 | Not promoted (experimental) |
| `O2` | C4 + OPT-3 (hybrid retrieval) | `0.49` | `0.5781` | `0.4562` | `0.5411` | 1 | Rejected |
| `O3` | Combined OPT-2 + OPT-3 | `0.52` | `0.5920` | `0.4898` | `0.5776` | 1 | Rejected |
| `K1` | Expanded C5 corpus (`1,274` chunks) | `0.55` | `0.6646` | `0.5178` | `0.5650` | 2 | Rejected (DEV drop) |

## 3. Runtime & Schema Reliability Profiles (Phase 11.5.2–11.5.6)
- `L4/L5` ultra-compact matcher reduced C4 tokens (`~430–462` → `~47–50`) but dropped DEV completion to `90/100` (`54%` accuracy, `confidence=2.0` error).
- `L6/L7` recovered `100/100` completion (`58%` accuracy, `55.69%` BalAcc) — did not pass `O0` screening gates; `O0` retained.
