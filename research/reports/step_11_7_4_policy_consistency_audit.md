# Step 11.7.4 — Targeted Policy Consistency Audit (PM-KISAN Case A)

## 1. Observed Policy Inconsistency in Phase 11.7.3 Case A

In Phase 11.7.3 Case A (`PM-KISAN`, `2026-12-21`), the generated answer stated:
> *"A small and marginal landholder farmer family for the calculation of the benefit is defined as a family comprising a husband, wife, and minor children up to 18 years of age who collectively own cultivable land up to 2 hectares..."*

## 2. Corpus Inspection Findings (`data/vector_store/chunks.json`)

- **`PMK_CABINET_2019` (effective `2019-05-31`):** Bundles both the **May 2019** Cabinet decision extending PM-KISAN *"to all eligible farmer families irrespective of landholding size"* AND **Chunk 3** from the **23 Feb 2019** press release (`Release ID: 1566056`), which contained the original 2-hectare cap.
- **`PMK_2020_GUIDELINES` (effective `2020-03-29`):** Confirms in Section 1/2 that the scheme applies to *"all landholding farmers' families in the country, having cultivable land"*, subject to **Section 4.1 Exclusions** (chunks 3–6: higher economic status, constitutional post holders, income tax payers, institutional landholders, Rs. 10,000+ pensioners).

## 3. Justified Assistant-Specific Safeguards Applied

1. **Prompt Guidance (`_ASSISTANT_SYSTEM_INSTRUCTION`):** Explicitly instructs the assistant to distinguish historical/superseded rules (e.g., an initial landholding cap removed by a later Cabinet extension or guideline) from current applicable rules, and to distinguish temporary withholding from permanent statutory exclusions.
2. **Subtopic Ranking (`_SUBTOPIC_KEYWORDS["exclusion_criteria"]`):** Added `"4.1"`, `"higher economic status"`, and `"not be eligible"` so statutory exclusion clauses in `PMK_2020_GUIDELINES` rank higher during eligibility queries.

No scheme-specific answers were hardcoded, and canonical `O0` verification and the frozen C4 corpus were left untouched.
