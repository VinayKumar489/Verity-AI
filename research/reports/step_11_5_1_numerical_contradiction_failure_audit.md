# Step 11.5.1 — Numerical Contradiction Failure Audit (`27d76238-b112-4226-94cc-000a7f68027a`)

## Case Overview
- **Run ID:** `27d76238-b112-4226-94cc-000a7f68027a` (`req-ccf64c99d50a`)
- **Input:** *"Under the PM-KISAN scheme, eligible farmer families receive financial assistance of Rs. 12,000 per year in three equal instalments."* (`PM-KISAN`, `2024-06-01`)
- **Actual Outcome:** `PARTIALLY_SUPPORTED` (`626.05s`, avg strength `0.71`; Claim 0 = `PARTIALLY_SUPPORTED` `0.65`, Claim 1 = `SUPPORTED` `0.78`).

## Confirmed Root Causes (Exact Code & Trace Evidence)

1. **Claim-Level D8 Branch `2b` Override ([verity/verification/final_decision.py](file:///d:/Verity%20AI/verity/verification/final_decision.py#L787-L814)):**
   - **C1 (`extractor.py:264`):** Extracted Claim 0 (`"The PM-KISAN scheme provides financial assistance of Rs. 12,000 per year."`) and Claim 1 (`"...three equal instalments."`).
   - **C4 (`matcher.py:662`):** Marked 3 official passages as `CONTRADICTS` and Evidence #3 (`PMK_CABINET_2019` chunk beginning `"s, in three equal instalments of Rs. 2,000 each..."`) as `NOT_RELEVANT` (`comp=0.3494`).
   - **D2 (`consistency.py`):** Detected `INCONSISTENT` (`mismatched_count=1`, `matched_count=0`) on 4 of 5 passages, explicitly flagging `Rs. 12,000` vs `Rs. 6,000` on 3 passages.
   - **D7 (`signal_aggregator.py`):** Synthesized `0 supporting, 3 contradicting, 4 disagreements`.
   - **D1 (`nli.py`):** Scored Evidence #3 (`NOT_RELEVANT` in C4, `INCONSISTENT` in D2) as `ENTAILMENT (0.992)` because `Rs. 6,000` was cut off at the chunk boundary.
   - **D8 (`final_decision.py:787-814`):** Because `supp_ids` contained Evidence #3 (via NLI entailment) and `contra_ids` contained Evidence #0–#2, execution entered `elif supp_ids and contra_ids:`. Line `804` (`not has_nli_entailment`) evaluated to `False`, falling through to `else:` (`line 811`) -> `PARTIALLY_SUPPORTED` (`partial_predicate_match`, `0.65`).
2. **Answer-Level Aggregation Masking ([verity/verification/final_decision.py](file:///d:/Verity%20AI/verity/verification/final_decision.py#L1092-L1109)):**
   - Even if Claim 0 had been `CONTRADICTED`, `aggregate_overall_decision` checks `elif n_supported > 0 and n_contradicted > 0:` (`line 1092`) -> `PARTIALLY_SUPPORTED`, and `elif n_supported > 0:` (`line 1106`) before `elif n_contradicted > 0:` (`line 1108`). Thus, Claim 1 (`three equal instalments` = `SUPPORTED`) masks a contradicted core monetary claim.
3. **Period-Unaware Monetary Pairing ([verity/verification/consistency.py](file:///d:/Verity%20AI/verity/verification/consistency.py#L564)):**
   - On Evidence #3 (where `Rs. 6,000` was absent), D2 compared annual `Rs. 12,000` against instalment `Rs. 2,000` (`"claim states Rs. 12,000, but evidence states Rs. 2,000"`) because both matched `beneficiary_markers` without enforcing `annually` vs `per installment` period alignment.

## Full Stage Trace
Persisted in [step_11_5_1_case_forensic_trace.json](file:///d:/Verity%20AI/research/reports/step_11_5_1_case_forensic_trace.json) (missing per-stage sub-timings and C1/C2/C4 Claim 0 cache payloads are marked unavailable).
