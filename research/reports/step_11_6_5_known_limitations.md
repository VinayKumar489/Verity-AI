# Verity AI — Known Limitations (Phase 11.6.5)

1. **Test B Abstention HTTP 502:** When Qwen3-4B honestly abstains on unanswerable questions by returning `cited_indices: []`, A6's strict citation guard returns `HTTP 502` instead of `200 INSUFFICIENT_EVIDENCE`.
2. **CPU Latency:** Fresh local generation took `71.704s` (Test A) and 3-claim verification took `506.371s` (Test C) on 15.68 GB RAM CPU-only hardware.
3. **Browser Automation Unavailable:** Chrome DevTools `DevToolsActivePort` was absent; interactive browser UI actions remain `PENDING MANUAL VALIDATION`.
4. **Benchmark Accuracy:** Canonical `O0` achieved `61.00%` DEV and `33.00%` held-out TEST accuracy; assistant outputs carry no claim of benchmark-validated answer accuracy.
5. **Pre-existing Legacy Test:** `test_consistency_checker_numerical_mismatch` remains `INCOMPLETE` (`similarity=0.07`).
