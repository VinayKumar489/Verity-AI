# 08 — Master Statistical Analysis

*Sources: `STATISTICAL_RECONCILIATION_REPORT.md` & `step_10_6_statistical_comparisons.json`.*

## 1. Primary Comparisons (Held-Out TEST, N=100)
| Comparison | Both Correct | Both Incorrect | B7-Only | Comp-Only | Diff | Exact McNemar p | Newcombe 95% CI | Wald 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **P1: B7 vs B5** | 13 | 53 | 20 | 14 | +6.0% | `0.3915` | `[-0.0536, 0.1715]` | `[-0.0537, 0.1737]` |
| **P2: B7 vs B6** | 17 | 44 | 16 | 23 | -7.0% | `0.3368` | `[-0.1883, 0.0513]` | `[-0.1916, 0.0516]` |

Neither primary difference is statistically significant at `alpha = 0.05`.

## 2. Secondary BH-FDR Comparisons (Held-Out TEST, N=100)
| Comparator | Diff (B7 − Comp) | B7-Only | Comp-Only | Exact McNemar p | BH-Adjusted p | Wald 95% CI |
|---|---:|---:|---:|---:|---:|---|
| **B1 (LogReg)** | -22.0% | 15 | 37 | `0.0032` | `0.0064` | `[-0.3546, -0.0854]` |
| **B2 (DecTree)** | -18.0% | 19 | 37 | `0.0222` | `0.0222` | `[-0.3224, -0.0376]` |
| **B3 (RandForest)** | -23.0% | 14 | 37 | `0.0018` | `0.0064` | `[-0.3625, -0.0975]` |
| **B4 (LinSVM)** | -21.0% | 18 | 39 | `0.0075` | `0.0100` | `[-0.3521, -0.0679]` |

## 3. False `SUPPORTED` Error Rates (TEST, N=100; 53 non-SUPPORTED, 27 CONTRADICTED)
- `B1`: `21` total (`11` on `CONTRADICTED`, `FAR_con = 0.4074`)
- `B2`: `30` total (`19` on `CONTRADICTED`, `FAR_con = 0.7037`)
- `B3`: `23` total (`15` on `CONTRADICTED`, `FAR_con = 0.5556`)
- `B4`: `27` total (`16` on `CONTRADICTED`, `FAR_con = 0.5926`)
- `B5`: `0` total (`0` on `CONTRADICTED`, predicts few `SUPPORTED` overall; `27%` accuracy)
- `B6`: `4` total (`0` on `CONTRADICTED`)
- `B7`: `2` total (`2` on `CONTRADICTED`, `FAR_non_sup = 0.0377`)
