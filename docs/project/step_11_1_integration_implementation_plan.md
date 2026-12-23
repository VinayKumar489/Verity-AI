# Step 11.1 — Shortest Reliable Integration Implementation Plan (Phase 11.2)

## Scope

Connect the existing v0-generated Next.js frontend ([Frontend/](file:///d:/Verity%20AI/Frontend/)) to the existing FastAPI backend ([verity/api/](file:///d:/Verity%20AI/verity/api/)) for the final-year demonstration without replacing the UI or expanding research scope.

## Ordered Steps

1. **Resolve Windows `node_modules` Linking (Prerequisite):**
   - Configure `node-linker=hoisted` in `Frontend/.npmrc` (or enable Windows Developer Mode) and reinstall/relink `Frontend` so `.bin`, `next`, and `tsc` execute cleanly via `pnpm dev` and `pnpm build`.
2. **Update API Client ([Frontend/lib/api.ts](file:///d:/Verity%20AI/Frontend/lib/api.ts)):**
   - Replace `POST /api/v1/verifications` with `POST /api/v1/verify` using `VerifyRequest` (`answer`, `scheme`, `reference_date`, `enable_external_search`, `persist: true`).
   - Replace `VerificationResponse` TypeScript types with `VerifyResponse` types matching [verity/services/schemas.py](file:///d:/Verity%20AI/verity/services/schemas.py).
   - Expand the 5-class `ClaimAssessment` union to support all 6 backend verdict categories (`SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`, `CONFLICTING_EVIDENCE`, `TEMPORALLY_UNDETERMINED`).
   - Increase the `AbortController` timeout (e.g., `600_000`–`1_200_000` ms) with clear progress/cancellation messaging for CPU-only inference.
   - Add `fetchVerifications()` calling `GET /api/v1/verifications` and `fetchVerificationDetail(id)` calling `GET /api/v1/verifications/{verification_id}`.
3. **Update Live Verification & History UI ([Frontend/components/live-verification.tsx](file:///d:/Verity%20AI/Frontend/components/live-verification.tsx), [Frontend/app/page.tsx](file:///d:/Verity%20AI/Frontend/app/page.tsx)):**
   - Map `VerifyResponse.claims`, `final_decision`, `ranked_evidence`, `temporal_results`, and `source_reliability` into the existing report cards.
   - Hydrate **Verification History** (and optionally **Overview** recent runs) from `GET /api/v1/verifications`.
   - Keep **Analytics**, **Evidence Explorer**, **Government Sources**, **AI Assistant**, and **Settings** clearly labelled as demo/UI-only or defer them; clarify the Settings retrieval checkbox so it does not claim active hybrid retrieval.
4. **End-to-End Smoke Verification:**
   - Start FastAPI (`uvicorn verity.api.main:app --host 127.0.0.1 --port 8000`) and Next.js (`pnpm dev` on `http://127.0.0.1:3000`).
   - Submit one synthetic claim in Verify Answer, confirm `200 OK` from `POST /api/v1/verify`, and confirm the persisted run appears in Verification History.
