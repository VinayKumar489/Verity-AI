# Verity AI — Phase 11.5.5.1 Forensic Matcher Reliability Audit

- **Root Cause of all 10 `L4`/`L5` Failures:** Qwen3-4B echoed the 0-based passage index `i` into the confidence field `c` (`c: 0, 1, 2` for `i: 0, 1, 2`) under the unconstrained alphabetical short-key schema `{"c", "i", "r"}`.
- **Calibration Note:** Matcher `c` is an uncalibrated model-emitted score, not a calibrated posterior probability.
- **Legacy Test Note:** `tests/test_evaluation_metrics.py::TestD2NumericalNormalization::test_consistency_checker_numerical_mismatch` returns `INCOMPLETE` due to pre-existing contextual-scope token similarity (`0.07`) between `82,000 fresh scholarships` and `5 million scholarships`, unrelated to ultra-compact recovery.
