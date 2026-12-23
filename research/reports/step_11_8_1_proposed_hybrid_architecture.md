# Step 11.8.1 — Proposed Hybrid Retrieval Architecture (Future Phase)

1. **Primary Path (Default, Frozen C4):** For the 5 canonical schemes, query local FAISS (`1,114` chunks) first. Keep `enable_external_search=false` for canonical `O0` verification.
2. **Optional Opt-In Fallback (Non-Benchmark / Experimental):** When the user explicitly checks **Allow Official Web Search (Tavily)** *and* either:
   - the selected scheme is `"Other / General Government Scheme"` (outside C4), **or**
   - local eligible evidence is empty / below `min_local_similarity_threshold=0.65`.
3. **Orchestration:** Call existing `ExternalEvidenceRetriever` (reusing `TavilyClient`, `ExternalSourceValidator`, `DocumentAcquirer`, and `multilingual-e5-small`), validate `temporal_status` and `authority_tier`, tag returned chunks with `is_external=True`, and pass them into `AssistantService` or `VerificationService` with transparent UI badges (`External Official Source — Retrieved via Tavily`).
4. **Isolation:** Never mutate `data/vector_store/faiss.index` or `chunks.json` with externally fetched documents.
