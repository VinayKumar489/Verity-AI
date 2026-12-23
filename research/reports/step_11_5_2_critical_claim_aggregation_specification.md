# Step 11.5.2 — Critical-Claim Aggregation Specification

Implemented under opt-in `enable_critical_claim_aggregation` in [verity/verification/final_decision.py](file:///d:/Verity%20AI/verity/verification/final_decision.py#L1063-L1120):

- **`_has_critical_attribute_contradiction(claim_decisions)`:**
  - Checks whether a `CONTRADICTED` claim carries a verified quantitative or exclusion reason (`NUMERICAL_OR_FACTUAL_MISMATCH`, `EVIDENCE_GROUNDED_NUMERIC_PRECEDENCE`, or `OFFICIAL_EXCLUSION_RULE_TRIGGERED`), AND
  - Checks whether the `SUPPORTED` claim(s) share connected non-stopword proposition tokens with the contradicted claim and express secondary schedule/delivery/qualifier cues (`instalment`, `equal`, `bank`, `transfer`, `dbt`, etc.).
- **Outcome:**
  - Connected contradicted core attribute + supported secondary clause -> `CONTRADICTED`.
  - Genuinely independent mixed claims or ambiguous criticality -> preserves `PARTIALLY_SUPPORTED`.
  - Historical C4 (`enable_critical_claim_aggregation=False`) -> preserves legacy `PARTIALLY_SUPPORTED`.
