# Verity AI — Phase 11.5.5.1 Candidate Selection Report

**Final Verdict:** `EXECUTION RECOVERED — ACCURACY SCREENING NOT PASSED`

## 1. Recovery & Composite DEV Results (100/100 Completed)
- **10/10 previously failed cases recovered** via `bounded_schema_repair` (0 escalations to canonical compact fallback needed, 0 errors).
- **Recovered L6/L7 Latency (10 failed cases):** Mean L6 recovery wall-clock `42.25s`, worst `68.28s` (`L7` cached replay `0.60s–2.94s`).

| System | Completed | Accuracy | Balanced Acc | Active Macro F1 | Weighted F1 | MCC | False SUP (on C) |
|---|---:|---:|---:|---:|---:|---:|---:|
| O0 | 100/100 | 61.00% | 64.49% | 0.5371 | 0.6228 | 0.4814 | 2 (1) |
| L4 | 90/100 | 54.00% | 52.46% | 0.4725 | 0.5806 | 0.3960 | 2 (1) |
| L5 | 90/100 | 54.00% | 52.46% | 0.4725 | 0.5806 | 0.3960 | 2 (1) |
| L6_composite | 100/100 | 58.00% | 55.69% | 0.4719 | 0.5905 | 0.4363 | 2 (1) |
| L7_composite | 100/100 | 58.00% | 55.69% | 0.4719 | 0.5905 | 0.4363 | 2 (1) |

## 2. Prespecified Screening Decision
- Execution completion (`100/100`) and safety (`2` false SUPPORTED, `1` on CONTRADICTED, `0` new fast-path regressions) **PASS**.
- Accuracy (`58.00%` vs `>=61.00%`), Balanced Accuracy (`55.69%` vs `>=64.49%`), Active Macro F1 (`0.4719` vs `>=0.5371`), and Weighted F1 (`0.5905` vs `>=0.6228`) **FAIL** the prespecified screening gates.
- Aspirational `90%+` targets were not achieved.
- **Selected Production Profile:** Retain **`O0` (Original frozen C4)**.
