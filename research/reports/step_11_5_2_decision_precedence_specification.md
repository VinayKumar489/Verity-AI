# Step 11.5.2 — Decision Precedence Specification (D8)

Implemented under opt-in `enable_evidence_grounded_numeric_precedence` in [verity/verification/final_decision.py](file:///d:/Verity%20AI/verity/verification/final_decision.py):

1. **Discount Irrelevant/Inconsistent NLI Entailment (`lines 681-693`):** When `ev.relationship == NOT_RELEVANT` or `ev_has_mismatch` (D2 `INCONSISTENT`), D1 `ENTAILMENT` does not populate `supp_ids` or `has_nli_entailment`, and a limitation note is recorded.
2. **Branch 2b Precedence (`lines 816-830`):** When `has_numerical_mismatch and not has_numerical_match`, verified D2+C4 numerical refutation yields `DecisionCategory.CONTRADICTED` with `DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH` (and `EVIDENCE_GROUNDED_NUMERIC_PRECEDENCE` / `IRRELEVANT_NLI_ENTAILMENT_DISCOUNTED` if an NLI entailment was present elsewhere without a numerical match).
3. **Preserved Safeguards:** Future/superseded/unreliable evidence remains excluded by D8.1; genuine distinct-source conflicts remain `CONFLICTING_EVIDENCE`; verified `has_numerical_match` is not overridden by unrelated mismatches.
