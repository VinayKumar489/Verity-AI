# Verity AI — Phase 11.8.12: Successful Run Forensic Audit

**Verdict:** `VALIDATED WITH DOCUMENTED LIMITATIONS — READY FOR APPLICATION CLOSURE`

## Confirmed Run Identifiers
- **Job ID:** `job-57d51ac71bf8`
- **Request ID:** `req-6c0204eb2ec5`
- **Saved Run ID (`verification_runs.id`):** `696cf2e7-d17e-4772-bb45-d95300dcc27f`
- **Persisted `source_answer_id`:** `external-final-004` *(note: screenshot/prompt expected `external-final-003`, actual stored label is `external-final-004`)*
- **Scheme:** `Pradhan Mantri MUDRA Yojana` (`query_scheme` & `custom_scheme_name`)
- **Retrieval Mode / Profile:** `EXTERNAL_OFFICIAL` · `EXT-OFFICIAL-V1`
- **Status / Persistence:** `COMPLETED` / `PERSISTED`
- **Processing Time:** `32,940.48 ms` (`32.9s`)
- **Claims:** `2` (`2 SUPPORTED`, `0 CONTRADICTED`), Overall: **`SUPPORTED` (`0.85`)**

## Summary of Findings
- Tavily discovery was **genuinely called** (`1` logical search, `5` candidates discovered/validated, `2` official HTML pages acquired, `1` failed SSL, `5` passages returned, `0` local C4 calls).
- Both atomic claims are **factually and numerically supported** by official Maharashtra MSME PMMY pages (`msme.maharashtra.gov.in` and its S3WaaS mirror `s3fd5a3f16c2001a93d9d64a1ec1d6196e.s3waas.gov.in`) with zero cross-scheme contamination.
- **Documented Minor Limitations:** (1) `multi_source_corroboration` (`+0.15` -> `0.85`) triggered across two URLs that belong to the same publishing authority (Maharashtra MSME + S3WaaS mirror); (2) `temporally_current` reason code is appended unconditionally in `final_decision.py` even when all passages are `TEMPORAL_UNDETERMINED`; (3) `32.9s` latency benefited from Ollama cache hits populated by Run 2 (`440.2s`); (4) `financialservices.gov.in` failed TLS verification (`CERTIFICATE_VERIFY_FAILED`); (5) `evidence_records.content_sha256` was `null` in PostgreSQL rows.
