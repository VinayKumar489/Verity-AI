# Step 11.8.3 — History and Evidence Explorer Validation

- **Evidence Explorer (`Frontend/app/page.tsx`):** Displays `"Official Web Evidence"` vs `"Local C4 Evidence"` pill badge using backend `item.is_external`, preserving scheme name, relationship, similarity, clickable official source link, and quote.
- **Verification History:** Preserves existing persisted run records displaying actual `query_scheme`, status, claim count, and timestamps. Missing `retrieval_mode`/`runtime_profile` columns on legacy summary endpoints are documented as a non-blocking backend enhancement opportunity (never fabricated).
- **Government Sources:** Clearly remains a read-only inventory of the frozen 1,114-chunk C4 corpus.
