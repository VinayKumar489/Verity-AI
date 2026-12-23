# Phase 11.8.13 — Temporal Reasoning Correction

Implemented `DecisionConfig.require_confirmed_temporal_for_current_reason: bool = False` (enabled `True` only in `EXT-OFFICIAL-V1`) in [final_decision.py](file:///D:/Verity%20AI/verity/verification/final_decision.py):
- `DecisionReason.TEMPORALLY_CURRENT` is only appended when at least one decisive supporting passage has `temporal_status == "VALID_AT_REFERENCE_DATE"`.
- When all decisive supporting passages have `TEMPORAL_UNDETERMINED` (no verified publication or effective date), `TEMPORALLY_CURRENT` is omitted and an explicit limitation is recorded without fabricating dates from retrieval timestamps.
- Mixed temporal validity (`VALID_AT_REFERENCE_DATE` + `TEMPORAL_UNDETERMINED`) appends `TEMPORALLY_CURRENT` while documenting that one or more passages lack verified dates.
- Superseded and future-effective evidence remain excluded when `allow_superseded_evidence=False` / `allow_future_evidence=False`.
