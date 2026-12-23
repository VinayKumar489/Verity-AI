# Verity AI — Phase 11.6.6 Assistant Quality Root-Cause Audit

- **Observed Browser Failure:** `"Who is eligible to receive benefits under the PM-KISAN scheme?"` (`89.8s`, `1` citation `PMK_HOME`, `TEMPORAL_UNDETERMINED`) returned a single paragraph focused on `01-02-2019` landholding exclusions and temporary withholding.
- **Proven Retrieval Root Causes (Zero-LLM Diagnostic):**
  1. Narrow `top_k=3` candidate retrieval surfaced `PMK_CABINET_2026` (intro) and `PMK_HOME` (exclusion/withholding), while `PMK_2020_GUIDELINES` (statutory exclusion rules) was buried at **Rank 10** (`sim=0.869`) and `PMK_CABINET_2019` (general landholding farmer family coverage) at **Ranks 4–5** (`sim=0.877`).
  2. Lack of source-diversity capping allowed repeated chunks from a single source to crowd out complementary sources.
  3. Empty `cited_indices` abstentions triggered `HTTP 502` instead of `200 INSUFFICIENT_EVIDENCE`.
