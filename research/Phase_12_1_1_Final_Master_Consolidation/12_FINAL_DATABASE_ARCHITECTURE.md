# 12 — Final Database Architecture (PostgreSQL)

Implemented in `verity/db/models/` (`SQLAlchemy 2.0` + `Alembic`) and orchestrated by `VerificationPersistenceCoordinator` (`verity/services/persistence_coordinator.py`):

1. **`verification_runs`:** `id` (UUID PK), `request_id`, `source_answer_id`, `query_scheme`, `reference_date`, `input_answer`, `status`, `claims_count`, `processing_time_ms`, `summary`, `processing_error`, `started_at`, `completed_at`, `created_at`.
2. **`claims`:** `id` (UUID PK), `verification_id` (FK -> `verification_runs.id`), `claim_identifier`, `claim_text`, `claim_index`, `claim_type`, `status`, `classification_category`, `classification_confidence`, `classification_rationale`, `created_at`.
3. **`evidence_records`:** `id` (UUID PK), `claim_id` (FK -> `claims.id`), `source_id`, `evidence_identifier`, `chunk_id`, `source_title`, `source_url`, `scheme_name`, `rank`, `page_number`, `end_page`, `similarity_score`, `composite_score`, `confidence`, `relationship_type`, `is_external`, `content_sha256`, `passage_quote`, `created_at`.
4. **`provenance_records`:** `id` (UUID PK), `evidence_record_id` (FK -> `evidence_records.id`), `source_id`, `original_url`, `published_at`, `effective_at`, `authority_tier`, `integrity_status`, `provenance_status`, `freshness_status`.
5. **`verification_signals`:** `id` (UUID PK), `claim_id` (FK -> `claims.id`), `signal_name` (D1–D7), `signal_status`, `confidence`, `details` (JSON), `explanation`, `created_at`.
6. **`external_search_logs`:** `id` (UUID PK), `verification_id` (FK -> `verification_runs.id`), `claim_identifier`, `query_text`, `provider`, `search_triggered`, `trigger_reason`, `candidates_discovered`, `documents_acquired`, `search_status`, `search_metadata` (JSON), `created_at`.
