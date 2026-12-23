# Verity AI — Phase 11.7.1 Structured Answer Specification (Hybrid Assistant)

- **Retrieval & Grounding:** Retain Phase 11.6.6 intent detection (`detect_question_intent`), wider candidate pool (`candidate_pool_k=12`) + intent expansion, strict scheme isolation, A3 temporal/source filtering, post-A3 deduplication, and source-diverse selection (`top_k=5`–`6`).
- **JSON Contract:** `{"status": "ANSWERED|INSUFFICIENT_EVIDENCE", "answer": str, "cited_indices": list[int], "limitations": list[str]}`.
- **Answer Formatting:** Enforce concise Markdown headings (`### General Eligibility`, `### Exclusion Criteria`, `### Exceptions & Conditions`, `### Verification & Procedural Notes`, `### Evidence Limitations`) and bullet lists, omitting unsupported sections.
- **Citation & Verification Invariant:** Every `cited_indices` entry must resolve to a retrieved eligible `EvidenceResult`; `verification_status` remains `NOT_YET_VERIFIED`.
