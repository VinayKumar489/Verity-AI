# Verity AI — Phase 11.8.4: Manual Browser Validation Checklist

**Current Status:** `PENDING MANUAL VALIDATION` (recommended after Phase 11.8.5 resolves `FrozenInstanceError` and acquisition blockers).

## Prerequisites
- PostgreSQL running and healthy.
- Ollama running with `qwen3:4b-instruct-2507-q4_K_M`.
- Backend started with process-scoped overrides (`SEARCH__ENABLED=true`, `SEARCH__ASSISTANT_ENABLED=true`, `SEARCH__VERIFICATION_ENABLED=true`).
- Frontend running at `http://localhost:3000`.

## Checklist
1. [ ] **Runtime Status Check:** Confirm `Settings` / runtime banner shows `EXTERNAL_OFFICIAL` available and `O0` fingerprint `ecc66bcea2705ef7` preserved.
2. [ ] **Local Isolation (`LOCAL_C4`):** Submit a `PM-KISAN` question in `LOCAL_C4` mode; verify zero external badges or URLs appear.
3. [ ] **Consent Gate (`EXTERNAL_OFFICIAL`):** Select an external Central scheme (e.g., `PM Vishwakarma`), leave cloud-search consent unchecked, submit, and confirm submission is blocked / HTTP `403`.
4. [ ] **External Central Scheme Assistant:** Check consent, submit a question on `PM Vishwakarma` (`gemini-2.5-flash`), verify answer displays `EXTERNAL_OFFICIAL` provenance badge, official URLs, `NOT_YET_VERIFIED` status, and expandable citations.
5. [ ] **External State Scheme Assistant:** Select `STATE` + `Andhra Pradesh` + `NTR Bharosa Pension Scheme`, test with Qwen Local or Gemini, verify state-specific citations.
6. [ ] **Non-Existent Scheme Abstention:** Submit `National Blue Mango Student Welfare Scheme XZQ847` and confirm graceful `INSUFFICIENT_EVIDENCE` with zero fabricated citations.
7. [ ] **Verify Answer Handoff (HTTP 202):** Click **Verify Answer** on a grounded external response, confirm background job enters `QUEUED`/`RUNNING` and completes cleanly without browser timeout.
8. [ ] **Verification History & Evidence Explorer:** Open the saved run and confirm `EXTERNAL_OFFICIAL` badges, original/final URLs, domain, and retrieval timestamp display properly.
