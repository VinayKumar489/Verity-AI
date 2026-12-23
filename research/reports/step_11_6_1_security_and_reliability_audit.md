# Verity AI — Phase 11.6.1 Security & Reliability Audit

- **Loopback Binding & Secret Safety:** All endpoints remain bound to `127.0.0.1:8000` / `localhost:3000`; no API keys or DB credentials are exposed in assistant responses.
- **Prompt Injection Mitigation:** Retrieved evidence passages are delimited as untrusted data and constrained by structured JSON schema output (`answer`, `cited_indices`, `insufficient_evidence`).
- **Hallucinated Citation Prevention:** Any out-of-range `cited_indices` are rejected/filtered by the backend; URLs and source IDs come exclusively from `EvidenceResult` / `sources.csv`.
- **Technical Error vs Factual Verdict:** HTTP/Ollama timeouts or JSON parse errors return `generation_status="FAILED"` or HTTP `502`/`504`, never a factual verdict.
- **Research Integrity:** Zero changes to `O0` verification logic, frozen C4 corpus, DEV/TEST datasets, or `research/Verity_AI_Research_Evaluation/`. Assistant outputs carry no claim of benchmark-validated answer accuracy.
