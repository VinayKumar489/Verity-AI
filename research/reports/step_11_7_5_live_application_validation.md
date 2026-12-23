# Step 11.7.5 — Hybrid Assistant Live Application Validation

**Verdict:** `HYBRID ASSISTANT VALIDATED — TARGETED RELIABILITY CORRECTIONS REQUIRED`  
**Generated:** 2026-12-22

## 1. Manual Browser Test Reconciled

- **Question:** `"Who is eligible to receive benefits under the PM-KISAN scheme?"` (`PM-KISAN`, `2026-12-22`, `gemini-2.5-flash`, `26.4s`, `3` citations)
- **Verification Run 1 (`0d22b86d-9af4-49de-9e8c-73db903d5867`):** `req-5e851ab31618`, `source_answer_id=asst-asst-5c19f549b8e7`, `processing_time_ms=1,353,365.37` (`1353.37s` processing / `1424.72s` user-observed wall time), exceeded the browser's `1200s` timeout.
- **Verification Run 2 (`9d909c52-c52b-4165-b9f7-04431ae90d59`):** `req-a74009ec5f54`, same `source_answer_id`, re-submitted at `11:11:56`, hit warmed local caches for all 10 claims, completed in `2,926.33 ms` (`2.93s`).
- **Observed Overall Verdict:** `PARTIALLY_SUPPORTED` (`5 SUPPORTED`, `2 CONTRADICTED`, `2 CONFLICTING_EVIDENCE`, `1 INSUFFICIENT_EVIDENCE`, average decision strength `0.77`, `PERSISTED`).

## 2. Key Audit Findings

1. **Duplicate Claim Extraction (20% Overhead):** 2 of 10 claims (`[3]/[4]` and `[8]/[9]`) were semantic duplicates caused by `StructuredAnswer` repeating facts across `paragraphs` and `bullets` before `structuredToPlainVerificationText` concatenated them.
2. **Policy Version Consistency:** `PMK_CABINET_2019` (`effective_date=2019-05-31`) contains Chunk 3 from the 23 Feb 2019 press release (`up to 2 hectares`), causing the superseded 2-hectare restriction to appear when the May 2019 removal passage was not co-retrieved.
3. **Classification Warning:** All 10/10 claims had `classification_category=None`, triggering `"Claim classification was partially or fully unavailable."` without blocking D8 verdicts.
4. **Provider Comparison:** Gemini Cloud (`gemini-2.5-flash`) delivered superior structure and ~5× lower latency (`18.5s` vs `96.4s` on PM-JAY), but experienced upstream `503 UNAVAILABLE` on PMUY (`Q_B`), where Qwen Local succeeded offline (`80.97s`).
