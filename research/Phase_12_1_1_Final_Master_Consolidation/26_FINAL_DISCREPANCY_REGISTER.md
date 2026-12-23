# 26 — Final Discrepancy Register

| ID | Discrepancy Observed | Resolution |
|---|---|---|
| DISC-01 | Phase 11.8.12 prompt referenced `external-final-003` for `job-57d51ac71bf8` | Confirmed persisted `source_answer_id` in DB & job JSON is `external-final-004` (`external-final-003` belonged to failed `job-a89d270a6838`). |
| DISC-02 | Phase 11.8.12 live run reported `decision_strength = 0.85` & `temporally_current` | Corrected in Phase 11.8.13 (`EXT-OFFICIAL-V1`): deterministic replay yields `0.70` (single authority) and omits `temporally_current` when undated. |
| DISC-03 | `pyproject.toml` specifies `requires-python >= 3.11` while `.venv` had no packages and live runtime uses `Python 3.10.11` | Documented accurately in `06_FINAL_TECHNOLOGY_STACK.csv`. |
| DISC-04 | Phase 10.4 initial B6 (`9%`) vs Phase 10.4.1 corrected B6 (`57%` DEV, `40%` TEST) | Corrected B6 is authoritative; `9%` preserved only as audit history. |
