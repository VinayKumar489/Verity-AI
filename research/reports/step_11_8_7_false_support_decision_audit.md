# Phase 11.8.7 — False-Support & Contradiction Decision Audit

## Claim 0 (`SUPPORTED`, strength `0.78`)
- **Claim:** *"The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana."*
- **Supporting Evidence Used:** `PMJAY_CABINET_2024` (*"5 Lakh rupees free health insurance cover"* for senior citizens 70+ under AB PM-JAY).
- **Stage-by-Stage Trace:**
  - **C4 Matcher:** `NOT_RELEVANT`
  - **D1 NLI:** `NEUTRAL` (`entailment=0.0002, contradiction=0.0018, neutral=0.9980`)
  - **D2 Numerical Consistency:** `CONSISTENT` (`matched_count=1`, `"Monetary amounts match: ₹5 lakh agrees with 5 Lakh rupees (500,000.00 INR)"`) — compared a MUDRA loan lower bound against a PM-JAY health insurance cover solely on bare currency value!
  - **D3 Temporal:** `TEMPORAL_UNDETERMINED` (no reference date)
  - **D5 / D6:** Tier 1 (`PMJAY_CABINET_2024`), reliability `1.00`
  - **D8 Decision Precedence:** Branch 2b promoted `NOT_RELEVANT` + `NEUTRAL` + `D2 CONSISTENT` to **`SUPPORTED`** (`0.78`).

## Claim 1 (`CONTRADICTED`, strength `0.83`)
- **Claim:** *"The Tarun category covers loans up to ₹10 lakh under Pradhan Mantri MUD-RA Yojana."*
- **Contradicting Evidence Used:** `PMUY_SUBSIDY_2025` (*"Targeted Subsidy for Pradhan Mantri Ujjwala Yojana Consumers for 2025-26 at Rs 12,000 cr"*).
- **Stage-by-Stage Trace:** C4 matcher classified `PMUY_SUBSIDY_2025` as `CONTRADICTS` (`confidence=0.9`), driving **`CONTRADICTED`** (`0.83`). The real-world claim is accurate under PMMY, so the contradiction is solely due to cross-scheme evidence contamination.
