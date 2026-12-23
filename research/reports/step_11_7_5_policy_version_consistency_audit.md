# Step 11.7.5 — Policy Version Consistency Audit

## Root Cause of the Persistent 2-Hectare Restriction

Inspection of `cache/gemini/409cdc524d9e189332303517d0e7bfc8c99d2aa6871db638c4678d97dae55be5.json` (`2026-12-22T16:16:11`) and `data/vector_store/chunks.json` confirms:

1. **Historical Content Inside a Newer Source Document:** `PMK_CABINET_2019` carries `effective_date=2019-05-31` and title *"Cabinet decision: PM-KISAN extended to all eligible farmer families irrespective of landholding size"*, but **Chunk 3** within that same file is the older **23 Feb 2019** PIB release (`Release ID: 1566056`) stating *"collectively own cultivable land upto 2 hectare"*.
2. **Retrieval Ranking & Missing Amendment Context:** Chunk 3 scored `similarity=0.9242` and was retrieved at index 0, while the May 2019 removal sentence was not co-retrieved in the top-7 passages.
3. **Result:** Even with Phase 11.7.4 prompt instructions, Gemini grounded strictly in the retrieved Chunk 3 text and emitted the superseded 2-hectare definition without amendment context.

*Frozen C4 corpus was not modified.*
