# Verity AI — Phase 11.6.6 Question Intent & Grounding Specification

- **Intent Detection (`detect_question_intent`):** Classifies queries into `exclusions`, `eligibility`, `benefits`, `documentation`, `application`, `temporal_amendment`, or `general`.
- **Assistant-Isolated Retrieval (`AssistantService`):** `candidate_pool_k=12` primary dense query + up to 8 intent-expanded secondary hits (0 LLM calls), followed by A3 temporal/scheme/source validation, post-A3 text deduplication, deterministic intent/temporal/authority reranking, and round-robin source-diverse selection (`top_k=5`).
- **Temporal & Logical Grounding:** Excludes `NOT_YET_EFFECTIVE` and `SUPERSEDED` passages, warns on `TEMPORAL_UNDETERMINED`, forbids inferring eligibility from the absence of exclusions, and distinguishes temporary withholding from permanent statutory ineligibility.
