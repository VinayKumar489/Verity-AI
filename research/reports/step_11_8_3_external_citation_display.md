# Step 11.8.3 — External Citation Display Specification

- `CitationCard` in `Frontend/components/ai-assistant.tsx` renders:
  - `"Official Web Evidence"` vs `"Local C4 Evidence"` badge
  - `"Retrieved via Tavily"` badge when `is_external && retrieval_provider === "tavily"`
  - `"Temporally Undetermined"` warning badge when `temporal_status === "TEMPORAL_UNDETERMINED"`
  - Official domain, authority tier, similarity score, published date, effective date, and **separate** retrieval date (`retrieval_timestamp.slice(0, 10)`)
  - Clickable link gated by `isSafeHttpUrl` (`http://` or `https://` only) using safe React JSX (zero raw HTML injection).
