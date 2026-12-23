# Step 11.1 — Existing Frontend Audit

## Stack & Environment

Audited from [Frontend/package.json](file:///d:/Verity%20AI/Frontend/package.json), [Frontend/tsconfig.json](file:///d:/Verity%20AI/Frontend/tsconfig.json), [Frontend/next.config.mjs](file:///d:/Verity%20AI/Frontend/next.config.mjs), and [Frontend/.env.example](file:///d:/Verity%20AI/Frontend/.env.example):

- **Framework:** Next.js `16.4.1`, React `^19`, TypeScript `5.7.3`, Tailwind CSS `^4.3.3` ([Frontend/app/globals.css](file:///d:/Verity%20AI/Frontend/app/globals.css)).
- **Runtime:** Node.js `v22.13.1`, pnpm `12.3.4`.
- **Configuration:** `next.config.mjs` sets `typescript: { ignoreBuildErrors: true }` and `images: { unoptimized: true }`. `.env.example` sets `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000`.
- **TypeScript / Build Check:**
  - `node Frontend/node_modules/.pnpm/typescript@5.7.3/node_modules/typescript/bin/tsc -p Frontend/tsconfig.json --noEmit` -> **Exit 0 (0 errors)**.
  - `cd Frontend; pnpm exec tsc --noEmit` -> **Exit 1** (`Access is denied (os error 5)` creating symlinks in `node_modules/.pnpm`). `Frontend/node_modules/.bin` and `next` binary are absent in the current workspace, blocking `next build` / `next dev` until `node_modules` is linked with `node-linker=hoisted` or Windows Developer Mode.

## Eight-Section Feature Audit ([Frontend/app/page.tsx](file:///d:/Verity%20AI/Frontend/app/page.tsx))

| Section | Classification | Demo Priority | Notes |
|---|---|---|---|
| Overview | Mock-data driven | Required (High) | Hardcoded `Metric` cards, `MiniTrend`, `stages`, and `runs.slice(0, 3)` |
| Verify Answer | Live API connected but incompatible | Required (Critical) | Renders `LiveVerification` ([live-verification.tsx](file:///d:/Verity%20AI/Frontend/components/live-verification.tsx)) calling `POST /api/v1/verifications` (incompatible with backend `POST /api/v1/verify`) |
| AI Assistant | UI-only | Optional (Low) | Displays notice that the AI generation route and provider contract are not present |
| Verification History | Mock-data driven | Required (High) | Hardcoded `runs` array with client-side search/sort |
| Evidence Explorer | Mock-data driven | Optional (Low) | Hardcoded `evidence` array; no global corpus search API |
| Government Sources | Mock-data driven | Optional (Low) | No source registry API; "Add source" routes to Verify Answer |
| Analytics | Mock-data driven | Optional (Low) | Explicitly badged `Demo data` and separated from FastAPI metrics |
| Settings | UI-only | Optional (Low) | Local state only; includes a `Hybrid semantic + keyword retrieval` checkbox even though frozen C4 uses dense retrieval (OPT-3 disabled) |

## API Client Audit ([Frontend/lib/api.ts](file:///d:/Verity%20AI/Frontend/lib/api.ts))

- **Timeout (Issue A):** `verifyAnswer()` sets a `120_000` ms (`120s`) `AbortController` timeout, which is shorter than CPU-only Ollama latency (`480s` per LLM call; up to `997.4s` for multi-claim runs in Phase 10.5.4.2).
- **Taxonomy (Issue B):** `ClaimAssessment` defines 5 lowercase values (`supported`, `contradicted`, `mixed`, `insufficient_evidence`, `assessment_incomplete`), whereas the backend produces 6 uppercase verdict categories (`SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`, `CONFLICTING_EVIDENCE`, `TEMPORALLY_UNDETERMINED`).
