# Phase 11.8.5 — Document Acquisition Correction

## Previous Blocker
In Phase 11.8.4 Test B, `PM Vishwakarma-Guidelines.pdf` (`21,449,357` bytes / ~20.46 MiB) exceeded the hard-coded `15,728,640`-byte (15 MiB) limit in `verity/search/document_acquirer.py`.

## Changes Implemented
- Added configurable `search.max_document_bytes: int = 26_214_400` (`25 MiB`) in `verity/config.py`.
- Updated `DocumentAcquirer` (`verity/search/document_acquirer.py`) to default to `get_settings().search.max_document_bytes`.
- Kept streaming download with strict actual byte counting (`65,536`-byte chunks).
- Hardened `Content-Length` precheck against malformed non-integer headers.
- Added `%PDF-` magic-header signature check before invoking PyMuPDF.
- Added `MAX_PDF_PAGES = 250` extraction safeguard.
- Updated `ExternalEvidenceRetriever` to try additional validated candidates when an earlier candidate fails acquisition (bounded by `max_external_docs`).

## Live Result
- `TEST_B` successfully downloaded and parsed `PM Vishwakarma-Guidelines.pdf` (`SHA-256: 086af1fbcb798c584d15c9cccc765d78e2271e5eeb6b53893d3fd9b7bd843208`).
- `TEST_C` acquired `pmindia.gov.in` HTML and `static.pib.gov.in` PDF (`936,293` bytes).
- `TEST_D` acquired AP official memo PDF (`sspensions.ap.gov.in`).
