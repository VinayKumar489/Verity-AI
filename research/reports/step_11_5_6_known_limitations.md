# Verity AI — Known Limitations (Phase 11.5.6)

1. **Benchmark Generalization:** Selected `O0` achieved `61.00%` DEV accuracy and `33.00%` held-out TEST accuracy; outputs must be treated as decision-support, not authoritative legal advice.
2. **Multi-Claim Aggregation on Test Case B:** Under canonical `O0`, decomposing `Rs. 12,000 per year in three equal instalments` into 2 claims yields `PARTIALLY_SUPPORTED` (`243.08s`) rather than `CONTRADICTED` because the supported instalment claim is aggregated alongside the monetary contradiction.
3. **CPU Latency:** Local Qwen3-4B CPU inference requires ~157s–252s per verification request on 15.68 GB RAM.
4. **Pre-existing Legacy Test:** `test_consistency_checker_numerical_mismatch` remains `INCOMPLETE` due to contextual scope similarity threshold (`0.07`).
