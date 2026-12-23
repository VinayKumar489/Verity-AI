# Step 11.8.2 — Extended Retrieval Architecture (`LOCAL_C4` vs `EXTERNAL_OFFICIAL`)

```
Question / Claim
  → resolve_scheme_context() (LOCAL_C4 canonical 5 vs EXTERNAL_OFFICIAL OTHER+custom)
  → enforce_external_search_gates() (flags + explicit consent + PII + TAVILY_API_KEY)
  → ExternalPolicyEvidenceService.discover_pool() (max_search_requests_per_operation=1)
      → build_minimized_query() (prefix tokens only, never full answer)
      → ExternalEvidenceRetriever (Tavily discovery → ExternalSourceValidator → DocumentAcquirer)
      → Snippet-only results discarded (discovery metadata only)
      → Cross-scheme & cross-state consistency filtering + deduplication
      → External provenance stamping (is_external=True, retrieval_provider="tavily", retrieval_timestamp)
  → AssistantService (0 LLM calls on empty evidence) OR VerificationService (EXT-OFFICIAL-V1)
```

Canonical `LOCAL_C4` requests never invoke Tavily and never fall back silently to external search.
