# Phase 11.8.5 — Immutable `EvidenceResult` Provenance Fix

## Root Cause
In Phase 11.8.4, `ExternalPolicyEvidenceService._stamp_external_provenance` directly mutated attributes (`ev.is_external = True`, etc.) on a frozen dataclass (`verity.retrieval.retriever.EvidenceResult`, `@dataclass(frozen=True)`), raising `FrozenInstanceError: cannot assign to field 'is_external'` during live Tests D and E.

## Fix Implemented
- Preserved `@dataclass(frozen=True)` on `EvidenceResult` with zero schema changes to canonical `O0`.
- Replaced direct mutation in `verity/search/external_policy_service.py` with `dataclasses.replace(ev, metadata=updated_meta, ...)` storing all external provenance keys (`is_external`, `retrieval_provider`, `retrieval_mode`, `retrieval_timestamp`, `government_level`, `state`, `original_url`, `final_validated_url`, `domain`, `document_content_hash`, `content_sha256`).
- Updated `AssistantService` citation construction (`verity/services/assistant_service.py`) to read external provenance from `ev.metadata` with direct-attribute fallback.
- Never fabricated `published_date` or `effective_date` from `retrieval_timestamp`.

## Verification
- Verified with **real frozen `EvidenceResult` instances** in `tests/test_step_11_8_5_tavily_reliability.py` (`test_01`–`test_06`, `test_26`, `test_27`).
- Verified live across `TEST_B` (`3` citations), `TEST_C` (`2` citations), and `TEST_D` (`1` citation) with zero `FrozenInstanceError`.
