# 12 — Master Hybrid AI Assistant Documentation

## 1. Providers & Configuration
- **Default (`ollama`):** `qwen3:4b-instruct-2507-q4_K_M`, offline capable, CPU-only, `max_output_tokens=640`, `top_k=5`.
- **Selectable Experimental (`gemini`):** `gemini-2.5-flash` (allowlisted: `gemini-2.5-flash`, `gemini-3.6-flash`, `gemini-3.8-flash`), `max_output_tokens=1024`, `gemini_top_k=7`, `timeout=60.0s`, `max_retries=1`, isolated cache `cache/gemini`.
- **Strict Separation:** Gemini is a post-benchmark application enhancement. It is **not** part of canonical `O0` verification (`ecc66bcea2705ef7`) and must not be attributed to historical C4 DEV/TEST metrics.

## 2. Safeguards & Features (Through Phase 11.7.6)
- Backend-only `GEMINI_API_KEY` (never exposed to frontend or logs).
- `contains_sensitive_pii` blocks Aadhaar, PAN, IFSC, and 9–18 digit numbers before cloud transmission (`HTTP 400`).
- Multi-intent detection (`detect_question_intents`), adaptive planning (`build_adaptive_answer_plan`), subtopic diversity, neighboring-chunk boundary expansion, and structured JSON output (`StructuredAnswer`).
- Server-side `cited_indices` validation; metadata resolved exclusively from retrieved `EvidenceResult` objects.
- Policy version overlay (`ASSISTANT_PROMPT_VERSION = "v11.7.6"`, `_ASSISTANT_CHUNK_POLICY_OVERLAY`) distinguishing bundled Feb 2019 2-ha cap from May 2019 extension.
- Zero silent fallback between providers; explicit **Retry** and **Switch & Retry** actions.
- Conservative handoff deduplication (`deduplicateHandoffStatements`) before `Verify Answer`, preserving `NOT_YET_VERIFIED`.
