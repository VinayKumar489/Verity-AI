# Phase 11.8.12 — Research vs. Application Boundary Report

Strict separation is preserved between:
- **A. Benchmark Research Architecture (`LOCAL_C4` / `O0`):**
  - Fingerprint: `ecc66bcea2705ef7`
  - Corpus: Frozen C4 (`1,114` chunks, `14` indexed docs, `19` registered sources)
  - DEV Accuracy: `61%` (balanced `64.49%`); Held-Out TEST Accuracy: `33%`
  - Zero external documents ever entered the frozen FAISS index; `configs/default.yaml` keeps `search.enabled=false`.
- **B. Post-Benchmark Application Extensions (`Gemini`, `Tavily`, `EXT-OFFICIAL-V1`):**
  - Isolated behind explicit opt-in flags, user consent, and `EXT-OFFICIAL-V1` decision safeguards.
  - External verification results (`job-57d51ac71bf8`) are never incorporated into historical DEV/TEST benchmark metrics.
