# Verity AI — Phase 11.8.5: Final Readiness Report

**Verdict:** `PARTIAL RECOVERY — DOCUMENTED LIMITATIONS REMAIN`

## Key Achievements
1. **Immutable `EvidenceResult` bug eliminated:** Replaced mutation with `dataclasses.replace` in `verity/search/external_policy_service.py`; zero `FrozenInstanceError` across 36 new real-dataclass tests and all 4 live external runs.
2. **Scheme relevance & fictional scheme safety fixed:** Generic words (`national`, `welfare`, `scheme`) no longer pass validation; alphanumeric scheme codes (`xzq847`) must match exactly. Live `TEST_E` rejected `5/5` candidates in `0.483s` with `0` LLM calls.
3. **25 MiB configurable PDF limit working:** Live `TEST_B` downloaded and parsed the official `21.45 MB` `PM Vishwakarma-Guidelines.pdf` cleanly.
4. **Network diagnosis resolved empirically:** `[WinError 10051]` from Phase 11.8.4 was a transient outage — all four `.gov.in` hosts now resolve IPv4, complete TLSv1.3, and serve content identically on default and IPv4-forced `httpx`.
5. **External metadata & failure semantics fixed:** `retrieval_mode="EXTERNAL_OFFICIAL"`, `runtime_profile="EXT-OFFICIAL-V1"`, `failure_category`, and real `ExternalSearchSummary` counts now propagate on all paths including early `INSUFFICIENT_EVIDENCE` returns.
6. **Live Assistant End-to-End Validated:** `TEST_B` (Central/Gemini), `TEST_C` (Central/Gemini), `TEST_D` (State/Andhra Pradesh/Qwen3), and `TEST_E` (Fictional/Abstention) all **PASSED** with real official citations and honest uncertainty disclosures.

## Remaining Limitations
- **`TEST_F` (HTTP 202 external verification job)** was responsibly **SKIPPED** because host RAM reached `93%` load (`0.973 GB` free) after Qwen3-4B loaded during `TEST_D`. Run `TEST_F` in a fresh session with the prepared claim: *"The Tarun category covers loans above ₹5 lakh and up to ₹10 lakh under Pradhan Mantri MUDRA Yojana."*
- **Temporal metadata on externally discovered PDFs/HTML** remains `TEMPORAL_UNDETERMINED` when Tavily does not return a verified publication/effective date (no dates are ever fabricated).
- **Manual browser E2E validation** of the Phase 11.8.3 UI with `EXTERNAL_OFFICIAL` enabled remains pending.
