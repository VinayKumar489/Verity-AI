# 11 — Master Application Validation

## 1. Automated Tests & Build (Through Phase 11.7.6)
- **Backend & Assistant & Jobs Regression Suite:** `207 passed, 0 failed, 0 skipped` in `108.38s` (`python -m pytest ... -q`, including `test_step_11_7_6_reliability.py`, `test_step_11_7_4_hybrid_frontend_api.py`, `test_step_11_7_3_structured_assistant.py`, `test_step_11_7_2_gemini_assistant.py`, `test_step_11_6_6_assistant_quality.py`, `test_step_11_6_2_ai_assistant.py`, `test_api_*`, `test_temporal.py`, `test_retriever.py`, `test_verification_service.py`, `test_config.py`).
- **Frontend TypeScript & Production Build:** `npx tsc --noEmit` and `pnpm build` (`Next.js 16.4.6 Turbopack`) both passed (`exit_code=0`).

## 2. Live Runtime Evidence
- **Phase 11.7.5 Reconciled Browser Run:** Uncached 10-claim run `0d22b86d` took `1353.37s` processing (`1424.72s` wall); warm cached replay `9d909c52` took `2.926s` (`PARTIALLY_SUPPORTED`, `0.77` avg strength).
- **Phase 11.7.6 Part A (`PM-KISAN`, `2026-12-22`, `gemini-2.5-flash`):** `PASSED` in `21.784s`, `5` citations, explicitly noted Feb 2019 2-ha cap was removed.
- **Phase 11.7.6 Part B (Single-claim background job `job-7e9664ed4f22`):** `PASSED` (`202 Accepted`, `elapsed_s=202.5s`, `wall_seconds=203.207s`, `PERSISTED` as `68ac05fa-d117-42bd-973c-d33999986b8d`, `worker_busy=false`).

## 3. User-Reported Final Manual Browser Observations (Supplementary Evidence)
*Labelled explicitly as user-reported observations (not independently re-queried in Phase 12.1):*
- **Manual Case A (PM-KISAN Gemini-generated eligibility answer):** `9` extracted claims (`6` supported, `1` contradicted, `1` insufficient evidence, `1` conflicting evidence), overall `PARTIALLY_SUPPORTED`, average decision strength `0.78`, reported processing time `1020.2s`, `PERSISTED`, claim classification availability warning displayed.
- **Manual Case B (`"Eligible farmer families receive Rs. 6,000 per year under the PM-KISAN scheme."`):** `1` claim, `SUPPORTED`, decision strength `0.93`, reported processing time `121.7s`, `PERSISTED`.
- **Note:** Decision strength is an internal aggregation score, **not** classification accuracy or a calibrated probability. Manual browser refresh recovery is validated deterministically via code/tests; live manual refresh confirmation is not asserted.
