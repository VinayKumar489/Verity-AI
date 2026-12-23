# 17 — Final Application Validation Summary (Phases 11.6–11.8.13)

| Area | Validation Type | Outcome |
|---|---|---|
| Backend Regression Matrix | Unit & Integration (`pytest`) | **367 passed, 0 failed, 0 skipped** (`19` suites, `172.26s`) |
| Frontend Build | `tsc --noEmit` & `pnpm build` | **PASSED** (`exit 0`, Next.js `16.4.6` Turbopack) |
| PM-KISAN Eligibility & Historical Amendments | Live + Replay (Phases 11.5.2, 11.7.6) | **VALIDATED** (`CONTRADICTED` on Rs 12,000, structured Gemini answer) |
| Hybrid AI Assistant (`TEST_B`, `TEST_C`, `TEST_D`, `TEST_E`) | Live Execution (Phase 11.8.5) | **VALIDATED** (PM Vishwakarma 21.45 MB PDF, PMMY, NTR Bharosa AP Qwen, Fictional 5/5 rejected) |
| MUDRA Live External Verification (`job-57d51ac71bf8`) | Live Execution (Phase 11.8.12) | **VALIDATED** (`SUPPORTED`, `32.94s` cached C1/C2/C4, `0` local C4 calls) |
| Source Independence & Temporal Reason Fix (`job-57d51ac71bf8`) | Deterministic Replay (Phase 11.8.13) | **VALIDATED** (`SUPPORTED`, `0.70`, no mirror bonus, no false `temporally_current`) |
| Verification History & Evidence Explorer Tabs | Code Inspection & API Tests | **IMPLEMENTED_NOT_LIVE_VALIDATED** (separate live browser E2E pending) |
