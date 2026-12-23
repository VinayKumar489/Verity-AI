# Research Findings

1. Random Forest (`B3`) achieved the highest overall TEST accuracy (`56.0%`) and macro F1 (`0.3496`), but produced `23` false `SUPPORTED` errors (`15` on `CONTRADICTED`).
2. `B7` (`Verity AI C4`) achieved `33.0%` TEST accuracy (`31.37%` balanced accuracy, `0.2622` macro F1) while holding false `SUPPORTED` errors to `2`.
3. `B7` exceeded `B5` (`+6.0%`, $p=0.3915$) and trailed `B6` (`-7.0%`, $p=0.3368$); neither primary difference was statistically significant.
4. `B7` exhibited a `-28.0%` DEV-to-TEST drop (`61.0% -> 33.0%`).
5. `C5` corpus expansion (`K1`) did not improve overall DEV accuracy (`55.0%` vs `61.0%`).
6. Aspirational `90%+` targets were not achieved.
