# Verity AI — Phase 11.8.5: Corrective Implementation Summary

**Verdict:** `PARTIAL RECOVERY — DOCUMENTED LIMITATIONS REMAIN`  
**Reference Date:** `2026-12-22`  
**Runtime Profile (Default Preserved):** `O0` (`ecc66bcea2705ef7`), `search.enabled=false`

## Summary of Targeted Corrections

1. **Immutable `EvidenceResult` Provenance Fix ([external_policy_service.py](file:///D:/Verity%20AI/verity/search/external_policy_service.py)):**
   - Replaced direct attribute mutation (`ev.is_external = True`) with immutable `dataclasses.replace(ev, metadata=updated_meta, ...)` reconstruction.
   - `EvidenceResult` remains strictly `@dataclass(frozen=True)` without removing `frozen=True` or using `object.__setattr__`.
   - Updated `AssistantService` citation builder to read external provenance from `ev.metadata` (with attribute fallback).
2. **Scheme Relevance & Fictional Scheme Safety ([scheme_validation.py](file:///D:/Verity%20AI/verity/search/scheme_validation.py), [source_validator.py](file:///D:/Verity%20AI/verity/search/source_validator.py), [external_policy_service.py](file:///D:/Verity%20AI/verity/search/external_policy_service.py)):**
   - Eliminated the `scheme.lower().split()[0]` fallback that reduced `"National Blue Mango Student Welfare Scheme XZQ847"` to `"national"`.
   - Added `extract_distinctive_scheme_tokens` and `matches_scheme_relevance` which strip generic welfare terms, require distinctive token overlap, and enforce exact matching for alphanumeric scheme identifier codes (e.g. `xzq847`).
3. **Configurable External PDF Acquisition Limit ([config.py](file:///D:/Verity%20AI/verity/config.py), [document_acquirer.py](file:///D:/Verity%20AI/verity/search/document_acquirer.py), [external_retriever.py](file:///D:/Verity%20AI/verity/search/external_retriever.py)):**
   - Added `search.max_document_bytes: int = 26_214_400` (`25 MiB`).
   - Kept streaming byte counting, safe `Content-Length` parsing, `%PDF-` magic-header validation, and `MAX_PDF_PAGES = 250` extraction bound.
   - Updated `ExternalEvidenceRetriever` to try subsequent validated candidates until `max_external_docs` are acquired.
4. **Failure Semantics & External Metadata ([external_policy_service.py](file:///D:/Verity%20AI/verity/search/external_policy_service.py), [assistant_service.py](file:///D:/Verity%20AI/verity/services/assistant_service.py)):**
   - Fixed telemetry field name mismatch (`candidate_count`, `validated_count`, `rejected_count`, `acquired_count` vs old non-existent names).
   - Added `failure_category` to `ExternalRetrievalTelemetry` and `AssistantGenerateResponse`.
   - Propagated `retrieval_mode="EXTERNAL_OFFICIAL"`, `runtime_profile="EXT-OFFICIAL-V1"`, `government_level`, `state`, `external_search_metadata`, and `failure_category` across all early `INSUFFICIENT_EVIDENCE` return paths.
5. **Real-Dataclass Regression Suite ([test_step_11_8_5_tavily_reliability.py](file:///D:/Verity%20AI/tests/test_step_11_8_5_tavily_reliability.py)):**
   - Added **36** deterministic test cases using real frozen `EvidenceResult` instances.
   - Combined run with `tests/test_step_11_8_2_tavily_backend.py`: **`79 passed, 0 failed` in `35.52s`**.
6. **Live Revalidation Outcomes:**
   - `TEST_B` (`PM Vishwakarma`, `gemini-2.5-flash`): **`PASSED`** (`COMPLETED`, `3` citations, `337.599s`, 21.45 MB PDF acquired & parsed!).
   - `TEST_C` (`Pradhan Mantri MUDRA Yojana`, `gemini-2.5-flash`): **`PASSED`** (`COMPLETED`, `2` citations, `6.034s`).
   - `TEST_D` (`NTR Bharosa Pension Scheme`, `STATE`, Andhra Pradesh, `qwen3:4b-instruct-2507-q4_K_M`): **`PASSED`** (`COMPLETED`, `1` citation, `117.247s`, zero `FrozenInstanceError`).
   - `TEST_E` (`National Blue Mango Student Welfare Scheme XZQ847`, `CENTRAL`): **`PASSED`** (`INSUFFICIENT_EVIDENCE`, `0` citations, `0.483s`, `5/5` candidates rejected, `0` Gemini calls).
   - `TEST_F` (External HTTP 202 verification job): **`SKIPPED`** — unsafe memory pressure after Qwen3-4B load (`0.973 GB` free / `93%` RAM load).
