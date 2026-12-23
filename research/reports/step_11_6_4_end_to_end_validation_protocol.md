# Verity AI — Phase 11.6.5 Bounded Live Smoke-Test Protocol

1. **Startup & Runtime Preflight:** Start local services via `scripts/start_verity_ai.ps1`; confirm `GET /api/v1/health/runtime` reports `profile_id="O0"` and `ollama_available=true`; record baseline RAM.
2. **Case 1 (Supported PM-KISAN Question):** Submit *"What is the annual financial assistance provided under PM-KISAN?"* under `PM-KISAN` (`2024-06-01`); inspect stage progress, elapsed time, `NOT_YET_VERIFIED` badge, and expandable citations.
3. **Case 2 (Insufficient Evidence):** Submit an out-of-corpus question under `PM-KISAN` (`2015-01-01` historical date); confirm `INSUFFICIENT_EVIDENCE` without fabricated citations.
4. **Case 3 (End-to-End Handoff to Verification):** Click **Verify Answer** on Case 1; confirm prefill, preserved original question, manual confirmation, real verification stage progress, final verdict, PostgreSQL persistence, and **Verification History** retrieval.
5. **Concurrency & Browser Checks:** Verify `HTTP 429` contention when a request is active and confirm conversation preservation when returning to **AI Assistant**.
