# 14 — Master Limitations and Future Scope

## Limitations
1. Small evaluation sample (`N=100` DEV, `N=100` TEST) with sparse minority classes (`CONFLICTING_EVIDENCE`=5, `TEMPORALLY_UNDETERMINED`=4).
2. DEV (4 active gold classes) vs TEST (6 active gold classes) asymmetry and `240s` vs `480s` timeout difference.
3. CPU-only `15.68 GB` RAM environment constrained evaluation to `qwen3:4b`; 7B/8B models untested.
4. High multi-claim verification latency (`~202s` for 1 claim, `1424.72s` uncached for 10 claims).
5. Gemini Cloud transient `503 UNAVAILABLE` spikes (`2/5` uncached live runs failed across 11.7.3 & 11.7.5).
6. Absence of independent chunk-level retrieval relevance annotations.
7. Batch C2 classification degrades gracefully to `None` on CPU timeouts with a UI warning.
8. `PMK_CABINET_2019` bundles Feb 23, 2019 text under `2019-05-31` metadata (mitigated only in the assistant layer via `v11.7.6`).
9. System is an academic prototype — **not** production-ready for autonomous government eligibility decisions.

## Future Scope
- Larger stratified multi-annotator benchmarks covering all 6 verdict classes in both DEV and TEST with chunk-level retrieval labels.
- GPU-accelerated inference and 7B/8B–14B model scaling studies.
- Clause-level chunking and explicit document-version graph linking amendments to superseded provisions.
- Per-claim C2 classification with schema-constrained fallback and cross-provider resilience queues.
