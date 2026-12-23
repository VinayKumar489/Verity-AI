# 10 — Final Hybrid AI Assistant Architecture (`A1–A7`)

- **Post-Benchmark Application Feature** (`verity/services/assistant_service.py`, `verity/api/routes/assistant.py`, `Frontend/components/ai-assistant.tsx`).
- **Providers:**
  - Default offline provider: `ollama` (`qwen3:4b-instruct-2507-q4_K_M`, `max_output_tokens=640`).
  - Selectable cloud provider: `gemini` (`gemini-2.5-flash`, `gemini_max_output_tokens=1024`, structured JSON schema with `direct_answer`, `sections`, `key_facts`, `evidence_limitations`, `cited_indices`). No silent fallback between providers.
- **Pipeline (`A1–A7`):**
  - `A1`: Request validation, PII/credential pre-cloud screening (`contains_sensitive_pii`), consent check for `EXTERNAL_OFFICIAL`.
  - `A2`: Intent detection & adaptive retrieval (`LOCAL_C4` subtopic/neighbor expansion vs `EXTERNAL_OFFICIAL` `discover_pool`).
  - `A3`: Temporal, scheme-isolation, and authority-tier eligibility filtering.
  - `A4–A5`: Evidence-grounded prompt construction with assistant-only policy version overlay (`v11.7.6`), 1 LLM call.
  - `A6–A7`: Strict citation index validation (`0..N-1`), immutable external provenance serialization, `NOT_YET_VERIFIED` status, and one-click deduplicated **Verify Answer** handoff to `POST /api/v1/verify/jobs`.
