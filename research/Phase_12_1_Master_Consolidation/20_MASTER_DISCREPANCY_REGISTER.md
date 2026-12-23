# 20 — Master Discrepancy Register

| ID | Issue | Source A | Source B | Resolution |
|---|---|---|---|---|
| `DISC-01` | Phase 10.6 vs 10.7 95% CI method | Wald paired CI (`[-0.0537, 0.1737]` for P1) | Newcombe Method 10 CI (`[-0.0536, 0.1715]` for P1) | Document both; prioritize prospectively approved Newcombe Method 10 CI per `STATISTICAL_RECONCILIATION_REPORT.md`. |
| `DISC-02` | Initial vs corrected B6 Standard RAG | Defective empty FAISS (`9%` DEV) | Corrected FAISS C4 (`57%` DEV, `40%` TEST) | Retain defective run strictly as audit history; report corrected B6 as authoritative. |
| `DISC-03` | `PMK_CABINET_2019` Chunk 3 bundled historical date | Document `effective_date=2019-05-31` | Chunk 3 text from Feb 23, 2019 (`Release ID: 1566056`) | Preserved frozen corpus; mitigated in assistant layer via `_ASSISTANT_CHUNK_POLICY_OVERLAY` (`v11.7.6`). |
| `DISC-04` | Verification latency `1424.72s` vs `2.926s` | Run 1 `0d22b86d` uncached (`1353.37s` proc / `1424.72s` wall) | Run 2 `9d909c52` warm cached replay (`2.926s`) | Always report cached vs uncached latency separately. |
| `DISC-05` | C2 `classification_category=None` on 10/10 claims | Persisted Run `9d909c52` | Expected C2 classification label | Documented as batch CPU failure/timeout graceful degradation; D8 unaffected; `O0` preserved. |
| `DISC-06` | Legacy `test_consistency_checker_numerical_mismatch` | Noted in earlier Phase 11.6.5 checklist | Core 207-test suite passes 207/207 | Track as pre-existing legacy test outside Phase 11.7–12.1 scope. |
