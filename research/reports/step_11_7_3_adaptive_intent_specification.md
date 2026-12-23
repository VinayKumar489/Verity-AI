# Step 11.7.3 — Adaptive Intent & Answer Planning Specification

## 1. Supported Intents (`detect_question_intents`)

Deterministic multi-intent detection in `verity/services/assistant_service.py` supports:
- `out_of_scope`
- `exclusions`
- `exceptions`
- `eligibility`
- `benefits`
- `payment_procedure`
- `documentation`
- `application`
- `policy_dates`
- `scheme_overview`

Backward-compatible `detect_question_intent(question)` is preserved for existing callers and Phase 11.6.6 tests.

## 2. Adaptive Answer Planning (`build_adaptive_answer_plan`)

- **Concise Factual Mode (`is_concise_factual = True`):** Triggered for narrow single-intent `benefits` or `policy_dates` questions (e.g., `"How much financial assistance is provided annually under PM-KISAN?"`). Caps retrieval at `min(3, top_k)` and instructs the model to emit a brief direct answer + 0–1 focused sections.
- **Comprehensive Mode (`is_concise_factual = False`):** Triggered for multi-intent or broad eligibility/overview questions. Expands `effective_top_k` to `gemini_top_k=7` (for `gemini`) and generates up to 2 bounded retrieval subqueries targeting uncovered subtopics (`direct_eligibility`, `beneficiary_definition`, `exclusion_criteria`, `exceptions`, `financial_context`, `payment_procedure`, `registration_and_verification`).
