# Phase 11.8.8 — Cross-Scheme Evidence Eligibility Gate

Before C4 matching in `EXTERNAL_OFFICIAL` mode (`VerificationService._process_single_claim`), each candidate passage must pass:
1. `is_external == True` and `retrieval_mode == "EXTERNAL_OFFICIAL"`
2. Non-empty `source_url` / `final_validated_url`
3. `authority_tier <= 2`
4. `matches_scheme_relevance(effective_scheme_name, f"{doc_title} {source_url} {evidence_text}")` (handles hyphenation/abbreviations such as `MUD-RA` -> `mudra`, rejects generic welfare words and unrelated schemes including unrelated passages in multi-scheme documents)
5. For `STATE` schemes, target `state` presence in passage/title/URL context.

Rejected passages are logged in `external_search.warnings` and never reach C4, D1, D2, D7, or D8.
