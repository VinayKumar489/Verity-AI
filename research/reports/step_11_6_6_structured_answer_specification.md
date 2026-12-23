# Verity AI — Phase 11.6.6 Structured Answer & Abstention Specification

- **Structured Schema (`_ASSISTANT_JSON_SCHEMA`):** `{"status": "ANSWERED|INSUFFICIENT_EVIDENCE", "answer": str, "cited_indices": list[int], "limitations": list[str]}` with `max_output_tokens=640`, `temperature=0.0`, `1` LLM call.
- **Graceful Abstention:** `status="INSUFFICIENT_EVIDENCE"` with `cited_indices=[]` returns `HTTP 200` (`generation_status="INSUFFICIENT_EVIDENCE"`, `verification_status="NOT_YET_VERIFIED"`). Substantive `status="ANSWERED"` with `cited_indices=[]` still raises `AssistantGenerationError` (`HTTP 502`).
- **Safe Frontend Rendering:** `StructuredAnswer` in `Frontend/components/ai-assistant.tsx` renders `###` headings, `-`/`*` bullets, numbered lists, and `**bold**` via pure React elements (zero HTML execution), and `toPlainVerificationText()` strips Markdown markers before Verify Answer handoff.
