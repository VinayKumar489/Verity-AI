# Phase 11.8.7 — Frontend Request Forensics

Inspected:
- [live-verification.tsx](file:///D:/Verity%20AI/Frontend/components/live-verification.tsx#L430-L459)
- [api.ts](file:///D:/Verity%20AI/Frontend/lib/api.ts#L502-L535)

## Findings
- **Request Payload Serialization (`submitVerifyJob`):** **Correct.** When `isExternalMode` is true, `live-verification.tsx` and `api.ts` transmit:
  - `scheme: "OTHER"`
  - `custom_scheme_name: "Pradhan Mantri MUDRA Yojana"`
  - `government_level: "CENTRAL"`
  - `state: null`
  - `retrieval_mode: "EXTERNAL_OFFICIAL"`
  - `enable_external_search: true`
  - `external_search_consent: true`
  - `source_answer_id: "external-final-001"`
- **Consent Reset Timing:** `setSchemeSelection(prev => ({ ...prev, externalSearchConsent: false }))` executes **after** `await submitVerifyJob(...)` returns, so it did **not** zero out consent before request serialization.
- **Note on Unretained Raw HTTP Body:** The exact wire JSON body is not logged on disk, so we verify from exact frontend source + backend `dedup_key` (`ca0c90a0...`) matching `EXTERNAL_OFFICIAL` + `"Pradhan Mantri MUDRA Yojana"`!
- **Display Fallback:** `LiveReport` renders `report.retrieval_mode ?? 'LOCAL_C4'` and `report.runtime_profile ?? 'O0'`, which reflected the backend's broken `LOCAL_C4` / `null` response.
