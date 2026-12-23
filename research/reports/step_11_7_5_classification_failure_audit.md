# Step 11.7.5 — Classification Failure Audit

- **Warning Observed:** `"Claim classification was partially or fully unavailable."`
- **Affected Claims:** `10 / 10` claims in `9d909c52-c52b-4165-b9f7-04431ae90d59` have `classification_category=None`, `classification_confidence=None`, and `classification_rationale=None`.
- **Impact on Final Decisions:** None (`0 / 10` claims blocked). D8 decision aggregation operates on retrieval, temporal, NLI, numerical, and source-reliability signals without requiring C2 classification labels. All 10 claims reached `status=COMPLETED` and contributed to the `PARTIALLY_SUPPORTED` (`0.77`) verdict.
- **Root Cause:** Local Qwen3-4B C2 classification calls either timed out or failed structured parsing on CPU during the 10-claim run and gracefully degraded to `None` with the user-facing warning.
