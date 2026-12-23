# Step 11.8.1 — External Search Feasibility Assessment

- **Existing 5 Schemes (Local FAISS C4):** Fully supported via `1,114`-chunk frozen FAISS index; keep local retrieval primary so `O0` reproducibility is preserved.
- **Additional Government Schemes (Tavily):** **High feasibility.** `SearchQueryBuilder` already generalizes to `["gov.in", "nic.in"]` when `scheme` is outside the 5 frozen schemes; `ExternalEvidenceRetriever` runs the existing B1–B6 ingestion + `intfloat/multilingual-e5-small` embedding pipeline.
- **Official Source Allowlisting:** Already implemented in `ExternalSourceValidator` (`13` Tier-1 domains + `gov.in`/`nic.in` boundary checks).
- **Evidence Extraction, Citation & Temporal Validation:** Reusable directly from `verity/ingestion/metadata.py`, `verity/verification/temporal.py`, and `AssistantService` citation validation.
- **Explicit Cloud-Search Consent & Experimental Config:** Requires an isolated `enable_external_search` flag (default `false`) in `AssistantConfig` and an explicit UI consent toggle showing that queries leave the local machine.
- **Estimated API Call Requirements:** `1` Tavily search call per uncached claim/question fallback (`max_results=5`, `max_external_docs=2` downloads).
