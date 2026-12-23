# Verity AI — Phase 11.8.4: Controlled Live Tavily Validation and End-to-End External Government Evidence Testing

**Verdict:** `PARTIAL VALIDATION — TARGETED CORRECTIONS REQUIRED`  
**Generated at:** `2026-12-22T13:44:09Z`  
**Reference Date:** `2026-12-22`  
**Runtime Profile (Default Preserved):** `O0` (`ecc66bcea2705ef7`)  
**Frozen C4 Corpus Integrity:** `all_frozen_ok = true` (1,114 chunks, 384-d `intfloat/multilingual-e5-small`)

---

## 1. Executive Summary

Phase 11.8.4 executed bounded live validation of the optional `EXTERNAL_OFFICIAL` Tavily-based government evidence retrieval workflow implemented in Phases 11.8.2 (backend) and 11.8.3 (frontend).

All safety gates, negative validations, and `LOCAL_C4` isolation checks **passed**. Four logical Tavily discovery searches were executed against live Indian government web sources within the 6-search budget. No Gemini or Qwen assistant generation calls were triggered because no live test reached generation with acquired passages.

Two real runtime blockers and one minor metadata gap were uncovered during live testing (which unit tests using `SimpleNamespace` mocks had masked):

1. **Critical Backend Integration Defect (`FrozenInstanceError`) — Tests D & E:**  
   `verity/search/external_policy_service.py` (`_stamp_external_provenance`, lines 122–136) mutates attributes (`ev.is_external = True`, etc.) directly on a **frozen dataclass** (`EvidenceResult`). When external documents were actually downloaded and parsed (Tests D & E), execution failed with `FrozenInstanceError: cannot assign to field 'is_external'`.
2. **Document Acquisition Network & Size Blockers — Tests B & C:**  
   - **Size cap exceeded:** `https://pmvishwakarma.gov.in/FileHandling/ViewFile/MiscFiles%5CPM%20Vishwakarma-Guidelines.pdf` is `21,449,357` bytes (~20.46 MB), exceeding `DEFAULT_MAX_BYTES = 15,728,640` bytes (15 MB) in `verity/search/document_acquirer.py`.
   - **Unreachable network (`[WinError 10051]`):** Direct `httpx` connections to `www.pib.gov.in`, `static.pib.gov.in`, and `www.pmindia.gov.in` failed with `[WinError 10051] A socket operation was attempted to an unreachable network`.
3. **Minor Early-Return Metadata Gap — Tests B & C:**  
   When `AssistantService.generate_answer` returns `INSUFFICIENT_EVIDENCE` due to zero eligible acquired passages, it leaves `retrieval_mode="LOCAL_C4"`, `runtime_profile="O0"`, and `external_search_metadata=null` instead of stamping `EXTERNAL_OFFICIAL`, `EXT-OFFICIAL-V1`, and the telemetry dictionary.

Because Tests B and C returned `INSUFFICIENT_EVIDENCE` with zero citations and Tests D and E hit `FrozenInstanceError`, **Test F (HTTP 202 external verification job)** was **SKIPPED** (no grounded short atomic claim was produced).

---

## 2. Safeguards & Tests Passed

| Check | Result | Detail |
|---|---|---|
| Process-scoped env override (`GET /api/v1/health/runtime`) | PASSED | `external_search_enabled=true`, `assistant_enabled=true`, `verification_enabled=true`, `tavily_configured=true`, `consent_required=true`, `O0` fingerprint preserved |
| Negative Test A — Missing consent | PASSED | HTTP `403` |
| Negative Test B — Missing scheme name | PASSED | HTTP `400` |
| Negative Test C — Missing state for `STATE` scheme | PASSED | HTTP `400` |
| Negative Test D — Synthetic PII blocked | PASSED | HTTP `400` |
| Test A — `LOCAL_C4` Isolation (PM-KISAN) | PASSED | `16.312s`, 3 local hits (`PMK_CABINET_2026`, `PMK_CABINET_2019`, `PMK_HOME`), `any_external=false` |
| Frozen reference artifact hashes | PASSED | `all_frozen_ok=true` before and after |
| Default config unchanged | PASSED | `configs/default.yaml` and `.env` untouched (`search.enabled=false` default) |

---

## 3. Live External Assistant & Verification Results

| Test ID | Scheme / Level | Provider | Outcome | Wall Time | Key Finding |
|---|---|---|---|---:|---|
| TEST_A | PM-KISAN (`LOCAL_C4`) | Local FAISS | PASSED | 16.312s | 3 local chunks, zero external contamination |
| TEST_B | PM Vishwakarma (`CENTRAL`) | `gemini-2.5-flash` | HTTP PASSED / `INSUFFICIENT_EVIDENCE` | 24.159s | PDF 21.45 MB > 15 MB limit; PIB `[WinError 10051]`; 0 Gemini calls |
| TEST_C | Pradhan Mantri MUDRA Yojana (`CENTRAL`) | `gemini-2.5-flash` | HTTP PASSED / `INSUFFICIENT_EVIDENCE` | 45.285s | `pmindia.gov.in` & `static.pib.gov.in` `[WinError 10051]`; 0 Gemini calls |
| TEST_D | NTR Bharosa Pension Scheme (`STATE`, Andhra Pradesh) | `ollama` | **FAILED** | 6.636s | `FrozenInstanceError: cannot assign to field 'is_external'` |
| TEST_E | National Blue Mango Student Welfare Scheme XZQ847 (`CENTRAL`) | `gemini-2.5-flash` | **FAILED** | 34.895s | `FrozenInstanceError: cannot assign to field 'is_external'` |
| TEST_F | External Verification Job (HTTP 202) | — | **SKIPPED** | — | No grounded atomic claim produced by Tests B/C |

---

## 4. API Call Accounting vs. Authorized Budget

| Operation | Used | Budget | Status |
|---|---:|---:|---|
| Tavily logical searches | 4 | 6 | Within budget |
| Gemini generation calls | 0 | 3 | Within budget (short-circuited on empty/failed retrieval) |
| Qwen assistant calls | 0 | 1 | Within budget |
| External verification job submissions | 0 | 1 | Skipped |

---

## 5. Readiness Verdict

**`PARTIAL VALIDATION — TARGETED CORRECTIONS REQUIRED`**

The feature is **not yet demonstration-ready** for live `EXTERNAL_OFFICIAL` end-to-end flows until the `FrozenInstanceError` bug, `[WinError 10051]` network behavior, document size handling, and early-return metadata stamping are resolved in a subsequent corrective phase (e.g., Phase 11.8.5). `LOCAL_C4` and the frozen `O0` verification pipeline remain fully intact and unaffected.

Manual browser checks remain `PENDING MANUAL VALIDATION` and are documented in [step_11_8_4_manual_browser_checklist.md](file:///D:/Verity%20AI/research/reports/step_11_8_4_manual_browser_checklist.md).
