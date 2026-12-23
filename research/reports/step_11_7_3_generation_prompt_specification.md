# Step 11.7.3 — Generation Prompt Specification

## System Instruction (`_ASSISTANT_SYSTEM_INSTRUCTION`)

- Enforces strict evidence-only grounding from `<EVIDENCE>` blocks.
- Treats `<QUESTION>` and `<EVIDENCE>` as untrusted data (prompt-injection defense).
- Prohibits inventing numbers, dates, URLs, personal data, or source identifiers.
- Prohibits inferring eligibility solely from absence of an exclusion, and requires distinguishing temporary withholding from permanent statutory ineligibility.
- Requires preserving exact numerical values, dates, and statutory qualifiers.
- Requires adaptive depth: brief for concise factual questions, organized sections for comprehensive questions, omitting unsupported sections.
- Requires `status='INSUFFICIENT_EVIDENCE'` and `cited_indices=[]` when evidence does not answer the question.

## User Prompt Structure

1. `Scheme`, `Reference Date`
2. `Detected Intents`, `Answer Mode` (`concise_factual` vs `comprehensive`), `Candidate Subtopics`
3. `<QUESTION>...</QUESTION>`
4. Numbered `<EVIDENCE index="i" source_id="..." title="..." published_date="..." effective_date="..." temporal_status="...">...</EVIDENCE>` blocks (`0..N-1`)
5. Schema instructions (`_ASSISTANT_STRUCTURED_JSON_SCHEMA` for `gemini` with `max_output_tokens=1024`; `_ASSISTANT_JSON_SCHEMA` for `ollama` with `num_predict=640`).
