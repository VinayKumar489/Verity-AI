# Step 11.7.3 — Frontend Response Contract (Prepared for Phase 11.7.4)

`POST /api/v1/assistant/generate` returns `AssistantGenerateResponse` with backward-compatible fields plus Phase 11.7.3 structured fields:

- **Backward-Compatible Fields:** `generated_answer` (always populated with clean Markdown), `citations[]`, `generation_status`, `verification_status` (`"NOT_YET_VERIFIED"`), `provider`, `model_identifier`, `elapsed_seconds`, `token_usage`, `warnings[]`.
- **New Structured Fields:**
  - `structured_answer`: `{ status, direct_answer, sections: [{ heading, paragraphs, bullets: [{ text, cited_indices }], cited_indices }], key_facts: [{ label, value, cited_indices }], evidence_limitations, cited_indices } | null`
  - `detected_intents`: `string[]`
  - `answer_plan`: `{ intents, is_concise_factual, planned_subtopics, retrieval_subqueries } | null`
- **Verification Handoff:** `generated_answer`, `scheme`, and `reference_date` remain directly transferable to `POST /api/v1/verify` without modification.
