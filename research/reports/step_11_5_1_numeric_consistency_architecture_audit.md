# Step 11.5.1 — Numeric Consistency Architecture Audit (D2)

Inspected [verity/verification/fact_extractor.py](file:///d:/Verity%20AI/verity/verification/fact_extractor.py) and [verity/verification/consistency.py](file:///d:/Verity%20AI/verity/verification/consistency.py):

- **What Works Well:**
  - Deterministic regex extraction (`fact_extractor.py`) supports `₹`, `Rs.`, `INR`, comma grouping, `crore`/`lakh`, and `BoundaryOperator` (`ABOVE`, `AT_LEAST`, `BELOW`, `AT_MOST`, `EXACTLY`, `APPROXIMATELY`).
  - `consistency.py` separates macro-budget amounts (`Rs. 75,000 crore` -> `EVIDENCE_VALUE_NOT_FOUND`) from beneficiary amounts (`beneficiary_markers` at `line 564`).
  - Period normalization maps (`lines 185-217`) recognize `annually`, `monthly`, and `installment`.
- **Identified Gaps:**
  1. **Annual vs. Instalment Pairing:** In run `27d76238`, Evidence #3 (`"...in three equal instalments of Rs. 2,000 each..."`) was paired against `"Rs. 12,000 per year"` because both triggered `beneficiary_markers` without requiring matching temporal period (`annually` vs `installment`).
  2. **Missing `quarterly` & `lakh` Guards in `consistency.py`:** `quarterly` is absent from the period map (`lines 185-217`), and `lakh` is not explicitly handled in `consistency.py` macro/beneficiary heuristics.
  3. **C1 Decomposition Disconnection:** Splitting `"Rs. 12,000 per year in three equal instalments"` into two separate claims severs the `3 × Rs. 2,000 = Rs. 6,000/yr` arithmetic link.
