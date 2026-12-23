# Verity AI — Phase 11.6.2 Grounded Prompt & Citation Specification

- **Pipeline (`AssistantService.generate_answer`):** A1 validation -> A2 `EvidenceRetriever.retrieve_evidence(top_k=3)` -> A3 scheme isolation + `TemporalValidator` (excludes `NOT_YET_EFFECTIVE`, `SUPERSEDED`) + `SourceReliabilityAssessor` (excludes untraceable/Tier>2) -> A4 untrusted-data `<QUESTION>`/`<EVIDENCE>` prompt -> A5 1 `OllamaClient.generate` call (`extra_params={"num_predict": 512, "temperature": 0.0}`) -> A6 strict `cited_indices` validation (rejects `bool`, out-of-range, empty) & metadata resolution from `EvidenceResult` -> A7 response with `verification_status="NOT_YET_VERIFIED"`.
- **Zero-LLM Abstention:** If 0 eligible passages remain after A3, returns `INSUFFICIENT_EVIDENCE` without calling the LLM.
