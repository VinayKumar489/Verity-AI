# Step 11.5.1 — Corrective Implementation Roadmap

## Prioritized Corrective Actions (For Phase 11.5.2 Upon Authorization)

1. **P0 — Fix D8 Claim-Level Numerical Contradiction Precedence (`final_decision.py:787-814`):**
   - Do not allow `NLI == ENTAILMENT` on a C4 `NOT_RELEVANT` / D2 `INCONSISTENT` chunk to suppress `CONTRADICTED` when `has_numerical_mismatch=True`, `has_numerical_match=False`, and C4/D2 refutation is present.
2. **P0 — Fix D8 Answer-Level Aggregation (`final_decision.py:1092-1109`):**
   - Ensure an explicitly contradicted core attribute (`FINANCIAL` / `ELIGIBILITY` claim) is not masked as `PARTIALLY_SUPPORTED` by a secondary `SUPPORTED` clause.
3. **P1 — Period-Aware D2 Monetary Pairing (`consistency.py`):**
   - Enforce `annually` vs `installment` vs `monthly` vs `quarterly` period compatibility before pairing monetary amounts; add `quarterly` and `lakh` coverage.
4. **P1 — Cut CPU Latency Below 120s (`matcher.py` & `verification_service.py`):**
   - Enable `compact_schema=True` in C4 `ClaimEvidenceMatcher` (already implemented at `matcher.py:658`) and evaluate `top_k=3` vs `5` in C4 to reduce output tokens from ~640 to ~150–200 per claim.
   - Evaluate deterministic/lightweight C2 pre-routing and real backend stage progress reporting.
5. **P2 — Validation & Fresh Evaluation:**
   - Run synthetic monetary/period unit tests + canonical 100-case DEV comparison (preserving frozen C4 and never tuning on exposed TEST).
