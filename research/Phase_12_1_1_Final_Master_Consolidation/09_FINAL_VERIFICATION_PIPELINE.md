# 09 — Final Verification Pipeline (`C1–C4`, `D0–D8`)

1. **Context & Mode Routing (`verification.py` + `VerificationService`):**
   - `LOCAL_C4` (`O0`): Uses frozen C4 FAISS `top_k=3` (`scheme`-isolated, `compact_schema=True`). Rejects `scheme="OTHER"`.
   - `EXTERNAL_OFFICIAL` (`EXT-OFFICIAL-V1`): Skips local FAISS (`0` local calls), runs 1 request-scoped `ExternalPolicyEvidenceService.discover_pool(...)`, applies cross-scheme/state/authority eligibility gate, clones per-claim `EvidenceResult`s via `dataclasses.replace`.
2. **Claim Stages (`C1–C4`):**
   - `C1` (`extractor.py`): Atomic factual claim extraction.
   - `C2` (`classifier.py`): Batch claim category classification (`FINANCIAL`, `ELIGIBILITY`, etc.).
   - `C3` (`retriever.py` / `external_retriever.py`): Dense retrieval (`multilingual-e5-small`).
   - `C4` (`matcher.py`): Claim-evidence relationship matching (`SUPPORTS`, `CONTRADICTS`, `PARTIALLY_SUPPORTS`, `NOT_RELEVANT`).
3. **Verification & Decision Stages (`D1–D8`):**
   - `D1` (`nli.py`): `cross-encoder/nli-deberta-v3-small`.
   - `D2` (`consistency.py`): Numerical, currency, duration, and polarity consistency.
   - `D3` (`temporal.py`): Reference-date temporal applicability (`VALID_AT_REFERENCE_DATE`, `NOT_YET_EFFECTIVE`, `SUPERSEDED`, `TEMPORAL_UNDETERMINED`).
   - `D4` (`contradiction.py`): Phase-aware contradiction vs policy-version conflict detection.
   - `D5` (`source_reliability.py`): Authority Tier `1–3` scoring.
   - `D6` (`provenance.py`): Traceability and SHA-256 integrity.
   - `D7` (`signal_aggregator.py`): Signal bundle synthesis.
   - `D8` (`final_decision.py`): Six-class verdict (`SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`, `CONFLICTING_EVIDENCE`, `TEMPORALLY_UNDETERMINED`). In `EXT-OFFICIAL-V1` only: excludes `NOT_RELEVANT` from decisive sets, requires relevant support for numeric `SUPPORTED`, enforces publishing-authority-aware `multi_source_corroboration`, and suppresses `TEMPORALLY_CURRENT` on `TEMPORAL_UNDETERMINED` evidence.
   - **Lifecycle Guard:** D8 exceptions emit `STAGE_FAILED` + `error_message` and `DECISION_FAILED`/`PARTIAL_FAILURE` (never silent `COMPLETED + null`).
