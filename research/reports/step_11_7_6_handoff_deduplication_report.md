# Step 11.7.6 — Conservative Handoff Deduplication Report

- **Implementation:** `deduplicateHandoffStatements` in `Frontend/components/ai-assistant.tsx` used by `structuredToPlainVerificationText`.
- **Rules:**
  1. Removes exact normalized duplicates.
  2. Merges semantic repetitions only when extracted numbers/dates AND negation/qualifier tokens (`not`, `no`, `never`, `except`, `exclude`, `withheld`, `ineligible`, `only`, `unless`) match identically and all content tokens of the candidate are already covered by a previously kept statement.
  3. Preserves original `generated_answer` and `structured_answer` intact in the Assistant UI; `O0` claim extraction (`C1`) is unchanged.
