# Verity AI — Phase 11.8.7: Manual Failure Forensic Audit (`external-final-001`)

**Verdict:** `ROOT CAUSES VERIFIED — READY FOR CORRECTION`  
**Audit Mode:** Strictly read-only (zero source, config, `.env`, or DB modifications)

## 1. Identified Persisted Run
- **Verification ID:** `cfccc879-862c-49f2-b53a-6da317be8b35`
- **Request ID:** `req-8b8abf76c917`
- **Job ID:** `job-5e2c58e40e18` (`client_request_id`: `ui-1797950024554-f6s4hh`)
- **Source Answer ID:** `external-final-001`
- **Persisted `query_scheme`:** `"OTHER"`
- **Processing Time:** `382,071.29 ms` (`382.07s`)
- **Claims Extracted:** `2` (`SUPPORTED`: `1`, `CONTRADICTED`: `1`, `overall_decision`: `PARTIALLY_SUPPORTED`, `decision_strength`: `0.805` / `0.81`)
- **`external_search_attempted`:** `false`
- **`retrieval_mode` / `runtime_profile`:** `"LOCAL_C4"` / `null` (rendered by UI fallback as `LOCAL_C4 · O0`)

## 2. Complete Causal Chain (Verified from Code & Job Artifacts)
1. **Frontend (`live-verification.tsx`, `api.ts`):** Correctly sent `scheme: "OTHER"`, `custom_scheme_name: "Pradhan Mantri MUDRA Yojana"`, `government_level: "CENTRAL"`, `retrieval_mode: "EXTERNAL_OFFICIAL"`, `enable_external_search: true`, `external_search_consent: true`.
2. **Backend `POST /api/v1/verify/jobs` (`verity/api/routes/verification.py` lines 321–363):**
   - Passed `"scheme": request.scheme` (`"OTHER"`) instead of `scheme_ctx.effective_scheme_name` (`"Pradhan Mantri MUDRA Yojana"`).
   - Omitted `retrieval_mode`, `custom_scheme_name`, `government_level`, and `state` when calling `service.verify_answer(...)`.
   - Omitted stamping `resp.retrieval_mode`, `resp.runtime_profile = "EXT-OFFICIAL-V1"`, `resp.government_level`, and `resp.state` before saving `job-5e2c58e40e18_result.json` (unlike synchronous `POST /verify`, which does stamp them).
3. **`VerificationService._verify_single_claim` (`verity/services/verification_service.py` lines 836–980):**
   - Always runs Local C4 FAISS retrieval **before** checking external search, treating Tavily as an optional fallback only when `not self._is_local_evidence_adequate(evidence_results)` (`any(score >= 0.65)`).
4. **`EvidenceRetriever._select_reference_date_aware` (`verity/retrieval/retriever.py` lines 394–476):**
   - Because `"OTHER"` (or `"Pradhan Mantri MUDRA Yojana"`) matches `0` chunks in the C4 corpus, `primary_pool` was empty and selection fell back to `secondary_pool` (all 1,114 cross-scheme chunks).
   - Generic overlap (`"Pradhan Mantri"`, `"5 lakh"`, `"10 lakh"`) produced cosine similarities `0.8439–0.8575` (`>= 0.65`) on PMAY-U, PM-JAY, and PMUY chunks.
   - `_is_local_evidence_adequate` returned `True`, so **Tavily was `CONFIRMED_NOT_CALLED`** (`status: "SKIPPED_LOCAL_SUFFICIENT"`).
5. **False `SUPPORTED` on Claim 0 (`external-final-001-c0-3ccf4784d344`):**
   - C4 matcher rated PM-JAY `NOT_RELEVANT`; D1 NLI rated it `NEUTRAL` (`0.998`).
   - D2 matched `₹5 lakh` (MUDRA loan) with `5 Lakh rupees` (PM-JAY 70+ health insurance) as `CONSISTENT` (`matched_count=1`).
   - D8 branch 2b promoted `NOT_RELEVANT` + `NEUTRAL` + `D2 CONSISTENT` to **`SUPPORTED`** (`0.78`).
6. **`CONTRADICTED` on Claim 1 (`external-final-001-c1-b16208dd28c3`):**
   - Rank 1 chunk was `PMUY_SUBSIDY_2025` (`Rs 12,000 cr` LPG subsidy, similarity `0.8463`).
   - C4 matcher rated it `CONTRADICTS` (`confidence=0.9`), yielding **`CONTRADICTED`** (`0.83`).
