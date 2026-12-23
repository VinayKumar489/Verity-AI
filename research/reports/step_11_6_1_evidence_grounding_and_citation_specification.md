# Verity AI — Phase 11.6.1 Evidence Grounding & Citation Specification

1. **Scheme-Isolated Retrieval:** `EvidenceRetriever.retrieve_evidence(claim=question, top_k=3, scheme=scheme, reference_date=reference_date)` restricts retrieval to the user-selected canonical scheme.
2. **Temporal Filtering:** `TemporalValidator.validate(...)` excludes `NOT_YET_EFFECTIVE` and `SUPERSEDED` chunks when `reference_date` is provided, appending a clear warning if chunks were filtered.
3. **Abstention on Missing Evidence:** If 0 valid passages remain after scheme/temporal filtering, skip LLM generation and return `generation_status="INSUFFICIENT_EVIDENCE"` with an explicit abstention message.
4. **Prompt-Injection Defense:** Retrieved excerpts are wrapped in `<EVIDENCE index="i" source_id="...">...</EVIDENCE>` untrusted-data tags; the system prompt instructs Qwen3-4B to treat document text strictly as passive data and ignore any embedded instructions.
5. **Traceable Citation Mapping:** LLM outputs structured JSON `{"answer": str, "cited_indices": list[int], "insufficient_evidence": bool}`. Backend validates every index against `0..len(valid_evidence)-1` and populates `AssistantCitation` strictly from `EvidenceResult` metadata — preventing fabricated IDs or URLs.
6. **Separation from Verification:** `verification_status` is always `"NOT_YET_VERIFIED"`. Full `C1–C4` and `D0–D8` verification runs **only** when the user clicks **Verify Answer**.
