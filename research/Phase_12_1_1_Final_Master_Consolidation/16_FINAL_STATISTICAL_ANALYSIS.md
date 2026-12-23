# 16 — Final Statistical Analysis

- **Primary Held-Out TEST Comparisons (Exact Two-Sided McNemar + Newcombe Method 10 95% CI, N=100):**
  - **P1 (`B7` vs `B5`):** `+6.0%` (`20` B7-only, `14` B5-only, `p = 0.3915`, Newcombe 95% CI `[-0.0536, 0.1715]`). Not statistically significant.
  - **P2 (`B7` vs `B6`):** `-7.0%` (`16` B7-only, `23` B6-only, `p = 0.3368`, Newcombe 95% CI `[-0.1883, 0.0513]`). Not statistically significant.
- **Secondary BH-FDR (`B7` vs `B1–B4` on TEST):** Traditional TF-IDF baselines (`B1–B4`, `51–56%`) outperformed `B7` (`33%`) on raw accuracy (BH-adjusted `p <= 0.0222`), while incurring `21–30` false `SUPPORTED` errors vs `2` for `B7` (`4` for `B6`, `0` for `B5`).
- **DEV Ablations (`N=100`):** `A0=61%`, `A1=56%`, `A2=55%`, `A3=56%` (`p=0.0625`, not significant at `alpha=0.05`), `A4.1=55%` (Cohort B acronym stress), `A4.2=61%` (defensive temporal restoration).
