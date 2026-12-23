# Step 11.7.3 — Answer Quality Root-Cause Audit

## 1. Historical Failure Reviewed

- **Phase 11.6.6 Browser Failure:** `"Who is eligible to receive benefits under the PM-KISAN scheme?"` (`89.8s`, `1` citation `PMK_HOME`, `TEMPORAL_UNDETERMINED`) returned a single paragraph focused on `01-02-2019` landholding dates and temporary withholding.
- **Phase 11.6.6 Saved Test A (`qwen3:4b-instruct-2507-q4_K_M`, `160.188s`):** Improved to `2` citations (`PMK_CABINET_2019`, `PMK_HOME`), but still omitted the family definition (`husband, wife, and minor children`) and statutory exclusion categories, and rendered as a single unformatted paragraph.

## 2. Root-Cause Classification

| Dimension | Finding in Frozen C4 / Assistant Pipeline |
|---|---|
| **Missing source coverage** | Frozen C4 corpus (1,114 chunks) contains `PMK_CABINET_2019`, `PMK_2020_GUIDELINES`, `PMK_CABINET_2026`, and `PMK_HOME`, so core PM-KISAN guidelines exist; however, detailed statutory exclusion clauses are spread across multiple PDF chunks. |
| **Retrieval ranking limitations** | Single-intent expansion + raw similarity ranking buried `PMK_2020_GUIDELINES` chunks below generic intro/portal chunks. |
| **Insufficient evidence diversity** | `top_k=5` with strict 1-per-source first pass limited multi-section Tier-1 PDFs (`PMK_2020_GUIDELINES`) from contributing distinct subtopic chunks. |
| **Truncated chunks** | Chunks in `data/vector_store/chunks.json` split mid-sentence (e.g., chunk 0/1 of `PMK_2020_GUIDELINES`), clipping surrounding context. |
| **Prompt design limitations** | Flat `{status, answer, cited_indices, limitations}` schema lacked explicit `direct_answer`, `sections`, `key_facts`, and adaptive depth planning. |
| **Output token budget limitations** | `640` tokens on local Ollama constrained multi-section structured responses; Gemini `1024` tokens gives headroom for structured JSON. |
| **LLM reasoning limitations** | Local 4B model tended to summarize the highest-similarity portal chunk rather than synthesizing across all retrieved passages. |
| **Frontend formatting limitations** | Deferred to Phase 11.7.4; backend now provides both `structured_answer` and clean Markdown `generated_answer`. |
