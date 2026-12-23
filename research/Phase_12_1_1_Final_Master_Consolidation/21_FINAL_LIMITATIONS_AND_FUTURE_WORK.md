# 21 — Final Limitations and Future Work

## Documented Limitations
1. **Held-Out TEST Generalization Gap (`B7`):** `61%` DEV accuracy dropped to `33%` (`0.2622` Macro F1) on `6`-class held-out TEST; `P1` (`+6%` vs `B5`) and `P2` (`-7%` vs `B6`) were not statistically significant.
2. **CPU-Only Inference Latency & RAM Constraints:** Local `qwen3:4b` on `15.68 GB` RAM requires `100–440s` uncached per multi-claim verification (mitigated by HTTP `202` background jobs and `cache/ollama`).
3. **External Temporal Metadata (`TEMPORAL_UNDETERMINED`):** Discovered `.gov.in` web pages often lack machine-readable publication/effective dates.
4. **TLS Intermediate CA Bundle (`financialservices.gov.in`):** Strict TLS rejected `financialservices.gov.in` due to missing local issuer certificate.
5. **Secondary UI Tab Live E2E:** `Verification History` and `Evidence Explorer` external badge rendering is verified by code inspection and unit/API tests rather than a separate live browser capture.

## Future Work
- Stronger multi-GPU or cloud-hosted verifier models evaluated on a larger multi-class benchmark.
- Automated structured date extraction from official gazettes/PDF headers (without fabricating retrieval dates).
- Updated `certifi`/India CCA root bundle configuration for `.gov.in` portals with incomplete chains.
