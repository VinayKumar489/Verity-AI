# Step 11.5.2 — Numerical Normalization Specification

Implemented under opt-in `enable_period_aware_numerical_consistency` in [verity/verification/consistency.py](file:///d:/Verity%20AI/verity/verification/consistency.py):

- **Currencies & Grouping:** Existing `fact_extractor.py` + `fact_normalizer.py` normalize `Rs.`, `INR`, `₹`, Indian/international commas, `lakh` (`1e5`), and `crore` (`1e7`).
- **Period Normalization & Alignment:** `_detect_monetary_period()` classifies context into `annually`, `monthly`, `quarterly`, or `installment`. When both claim and evidence carry explicit differing periods (e.g. `Rs. 12,000 per year` vs `Rs. 2,000 per instalment`), naive direct pairing is blocked (`_find_compatible_candidates`).
- **Scope & Boundary Checks:** Macro-budget (`crore`/`outlay`/`>=1e7`) and state top-up passages remain excluded from central beneficiary comparisons; `guaranteed`/`fixed` claims paired against `up to`/`at most`/`maximum` upper limits return `ComparisonStatus.MISMATCH` (`Boundary conflict`); `approximately`/`about`/`around` amounts allow `rel_tol=0.05`.
