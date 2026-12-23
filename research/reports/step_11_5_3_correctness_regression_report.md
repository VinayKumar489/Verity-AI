# Step 11.5.3 — Correctness & Regression Report

- **5% Tolerance Audit (`consistency.py`):** Verified deterministically that `Rs. 6,300` vs `Rs. 6,000` (5% difference, exact phrasing) returns `INCONSISTENT` (`mismatched_count=1`), whereas `approximately Rs. 6,200` vs `Rs. 6,000` returns `CONSISTENT` (`matched_count=1`). Exact monetary contradictions are never suppressed.
- **L2 Live Correctness:** Both mandatory PM-KISAN smoke tests succeeded (`Case 1: Rs. 12,000/yr` -> `CONTRADICTED`, strength `0.95`; `Case 2: Rs. 6,000/yr` -> `SUPPORTED`, strength `0.78`).
- **L1 Live Correctness:** Both cases also succeeded (`CONTRADICTED`, `SUPPORTED`) under `top-3` retrieval because `top-3` excluded the truncated `NOT_RELEVANT` passage #4 that caused NLI confusion in `L0` (`top-5`); however, `L2` (`C4-Revised`) provides the deterministic D2+D8 safeguard even when `NOT_RELEVANT` NLI entailment or 2-claim splitting occurs.
- **Preservation:** `0` TEST records accessed; all 6 frozen historical reference hashes verified intact (`all_frozen_ok: true`).
