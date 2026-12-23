# Step 11.8.2 — External Provenance Specification

Every external passage stamped by `ExternalPolicyEvidenceService._stamp_external_provenance()` preserves:
- `is_external: true`
- `retrieval_provider: "tavily"`
- `retrieval_mode: "EXTERNAL_OFFICIAL"`
- `retrieval_timestamp` (ISO-8601 UTC — never substituted for `effective_date`)
- `government_level`, `state`
- `original_url`, `final_validated_url`, `domain`
- `document_content_hash` (SHA-256)
- `published_date` / `effective_date` (kept `None` / `TEMPORAL_UNDETERMINED` when absent from source document)
- `authority_tier`, `similarity_score`, `source_id`, `chunk_id`, `evidence_text`.
