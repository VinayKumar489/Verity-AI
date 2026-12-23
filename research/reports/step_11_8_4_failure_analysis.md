# Verity AI — Phase 11.8.4: Failure Analysis & Root Cause Report

This document details every failure and gap observed during Phase 11.8.4 live testing. **No production code was modified during Phase 11.8.4.**

---

## 1. Critical Defect: `FrozenInstanceError` in `_stamp_external_provenance`

- **Affected tests:** `TEST_D` (`NTR Bharosa Pension Scheme`, `STATE`, Andhra Pradesh, `6.636s`) and `TEST_E` (`National Blue Mango Student Welfare Scheme XZQ847`, `CENTRAL`, `34.895s`).
- **Exception:** `FrozenInstanceError: cannot assign to field 'is_external'`
- **Exact location:** [external_policy_service.py](file:///D:/Verity%20AI/verity/search/external_policy_service.py#L106-L137) (`ExternalPolicyEvidenceService._stamp_external_provenance`).
- **Root cause:** `EvidenceResult` returned by `ExternalEvidenceRetriever.discover_and_retrieve` is a frozen dataclass (`@dataclass(frozen=True)`), yet `_stamp_external_provenance` performs direct attribute mutation:
  ```python
  ev.is_external = True
  ev.retrieval_provider = "tavily"
  ev.retrieval_mode = RETRIEVAL_MODE_EXTERNAL
  ...
  ```
- **Why unit tests missed it:** Phase 11.8.2 unit tests mocked retrieved evidence with mutable `types.SimpleNamespace` objects rather than real frozen `EvidenceResult` instances.
- **Recommended fix (for Phase 11.8.5):** Replace direct assignment with `dataclasses.replace(ev, ...)` (if those fields exist on `EvidenceResult`) or wrap each item in an explicit mutable provenance DTO/record. Add a unit test using a real frozen `EvidenceResult` instance.

---

## 2. Network Unreachable: `[WinError 10051]` on Official `.gov.in` Hosts

- **Affected tests:** `TEST_B` (`www.pib.gov.in`) and `TEST_C` (`www.pmindia.gov.in`, `static.pib.gov.in`).
- **Error:** `Download failed: [WinError 10051] A socket operation was attempted to an unreachable network`
- **Location:** [document_acquirer.py](file:///D:/Verity%20AI/verity/search/document_acquirer.py#L77-L87) (`DocumentAcquirer._get_client`).
- **Likely cause:** On Windows hosts without global IPv6 routing, `httpx.Client` can attempt an IPv6 (`AAAA`) socket connection before falling back, or the target host/route may be unreachable on the local network.
- **Recommended fix (for Phase 11.8.5):** Configure explicit IPv4 transport (`httpx.HTTPTransport(local_address="0.0.0.0")`) or retry with IPv4 fallback when `OSError.winerror == 10051`, while keeping SSRF DNS validation intact.

---

## 3. Document Size Limit Exceeded on Official Government PDF

- **Affected test:** `TEST_B` (`PM Vishwakarma`).
- **URL:** `https://pmvishwakarma.gov.in/FileHandling/ViewFile/MiscFiles%5CPM%20Vishwakarma-Guidelines.pdf`
- **Observed size:** `21,449,357` bytes (~20.46 MB).
- **Configured limit:** `DEFAULT_MAX_BYTES = 15,728,640` bytes (15 MB) in [document_acquirer.py](file:///D:/Verity%20AI/verity/search/document_acquirer.py#L33).
- **Recommended fix (for Phase 11.8.5):** Consider making the limit configurable (e.g., `25 MB` or `30 MB`) with strict streaming byte cap and memory guard, or rank/prefer lighter official HTML/press-release pages alongside large PDF guidelines.

---

## 4. Minor Metadata Gap on Early-Return `INSUFFICIENT_EVIDENCE`

- **Affected tests:** `TEST_B` and `TEST_C`.
- **Observed behavior:** Both responses returned:
  - `retrieval_mode: "LOCAL_C4"`
  - `runtime_profile: "O0"`
  - `external_search_metadata: null`
  even though the request ran in `EXTERNAL_OFFICIAL` mode and captured Tavily warnings.
- **Recommended fix (for Phase 11.8.5):** On the early `INSUFFICIENT_EVIDENCE` return path inside `AssistantService.generate_answer`, explicitly propagate `retrieval_mode=scheme_ctx.retrieval_mode`, `runtime_profile="EXT-OFFICIAL-V1"` (when external), and `external_search_metadata`.
