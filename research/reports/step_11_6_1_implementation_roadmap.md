# Verity AI — Phase 11.6.1 Implementation Roadmap (Pending Authorization)

1. **Step 1 — Shared Concurrency Lock:** Extract `_verification_lock` from `verity/api/routes/verification.py` into `verity/api/concurrency.py` and share across `verification.py` and `assistant.py`.
2. **Step 2 — Backend Assistant Service:** Create `verity/services/assistant_service.py` reusing `get_verification_service()` singletons (`evidence_retriever`, `temporal_validator`, `llm_client`), enforcing scheme isolation, temporal filtering, prompt-injection delimiters, structured JSON output (`max_output_tokens=512`), and traceable citation mapping.
3. **Step 3 — FastAPI Assistant Routes & Schemas:** Add `AssistantGenerateRequest`/`AssistantGenerateResponse` in `verity/api/schemas.py` and `POST /api/v1/assistant/generate` + `GET /api/v1/assistant/progress/{client_request_id}` in `verity/api/routes/assistant.py`, registered in `verity/api/routes/__init__.py`.
4. **Step 4 — Frontend AI Assistant & Handoff:** Implement `Frontend/components/ai-assistant.tsx`, wire `generateAssistantAnswer`/`fetchAssistantProgress` in `Frontend/lib/api.ts`, add `initialDraft` handoff to `Frontend/components/live-verification.tsx`, and replace the `Deferred Feature` placeholder in `Frontend/app/page.tsx`.
5. **Step 5 — Deterministic Tests & Bounded Live Validation:** Add unit/API tests (grounding, citation validation, temporal exclusion, abstention, shared lock `429`, progress), run `npx tsc --noEmit` & `pnpm build`, and execute bounded live generation + Verify Answer handoff.

**Acceptance Criteria:** 1 LLM call per answer, 100% traceable citations, explicit `NOT_YET_VERIFIED` status, working one-click handoff to `Verify Answer`, shared lock preventing concurrent CPU inference, and all 6 frozen hashes preserved.
