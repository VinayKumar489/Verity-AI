# Step 11.8.3 — Verification Handoff Validation

- Extended `VerificationHandoffPayload` with `retrieval_mode`, `custom_scheme_name`, `government_level`, and `state`.
- Updated `structuredToPlainVerificationText` to include `key_facts` (`"Label: Value."`) alongside `direct_answer`, `sections.paragraphs`, and `sections.bullets` before conservative deduplication (`deduplicateHandoffStatements`).
- When handed off to `LiveVerification`, external mode prefills `OTHER` + custom scheme metadata, leaves `externalSearchConsent: false` (**fresh consent required**), and waits for explicit user submission.
