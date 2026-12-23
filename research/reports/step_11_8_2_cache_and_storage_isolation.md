# Step 11.8.2 — Cache and Storage Isolation

- **Frozen C4 Corpus Untouched:** `data/vector_store/faiss.index` and `chunks.json` are never written by `EXTERNAL_OFFICIAL` retrieval (`persist_external_embeddings: false`).
- **Cache Key Isolation (`compute_external_cache_key`):** SHA-256 over `retrieval_mode`, `scheme_name`, `government_level`, `state`, `reference_date`, `provider`, `prompt_version`, `evidence_hash`, and `text`.
- **Job Deduplication Isolation (`compute_dedup_key`):** Includes `retrieval_mode`, `custom_scheme_name`, `government_level`, and `state` so local and external (or different-state) jobs never collide.
- **Database Compatibility:** Reuses existing PostgreSQL `external_search_logs` table with zero destructive migrations.
