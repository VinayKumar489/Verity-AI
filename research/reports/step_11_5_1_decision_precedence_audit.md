# Step 11.5.1 — Decision Precedence Audit (D8)

Audited [verity/verification/final_decision.py](file:///d:/Verity%20AI/verity/verification/final_decision.py):

1. **Claim-Level Precedence Defect (`lines 787-814`):**
   - `supp_ids` includes any eligible evidence with `NLI == ENTAILMENT`, even when C4 Matcher scored it `NOT_RELEVANT` (`comp=0.3494`) and D2 scored it `INCONSISTENT` (`mismatched_count=1`).
   - In `elif supp_ids and contra_ids:`, `has_nli_entailment = True` blocks `CONTRADICTED` at `line 804` (`and not has_nli_entailment`) and forces `PARTIALLY_SUPPORTED` at `line 811`, even with `0` D2 matches and `3–4` D2 mismatches.
2. **Answer-Level Precedence Defect (`lines 1092-1109`):**
   - `elif n_supported > 0 and n_contradicted > 0:` (`line 1092`) always yields `PARTIALLY_SUPPORTED`.
   - When an answer pairs a contradicted core attribute (monetary amount) with a supported secondary clause (instalment count), `PARTIALLY_SUPPORTED` masks the factual contradiction.
   - **Policy Recommendation:** Distinguish genuinely independent multi-claim partial support from contradicted core-attribute claims (e.g., if any core `FINANCIAL` / `ELIGIBILITY` claim is `CONTRADICTED` with D2/C4 corroboration, overall verdict should be `CONTRADICTED` or explicitly flagged rather than `PARTIALLY_SUPPORTED`).
