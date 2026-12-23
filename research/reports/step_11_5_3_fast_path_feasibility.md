# Step 11.5.3 — Fast-Path & Runtime Optimization Feasibility

## Why `C4_match` Still Consumes 124s–164s Per Claim
Even with `compact_schema=True` and `top_n_evidence=3`, `ClaimEvidenceMatcher` outputs `430–462` tokens per claim (`~100–120s` generation + `~27–65s` prompt eval on CPU). Meanwhile, `D1_nli` takes `0.55s–3.64s` and `D2–D8` take `<0.09s` combined.

## Optimization Mechanisms Evaluated
1. **Schema Token Reduction (`C4_match`):** Trimming per-passage `rationale` length in `_COMPACT_MATCHER_JSON_SCHEMA` (e.g., `<= 120` output tokens vs `~450`) is the highest-leverage CPU optimization (~80–100s saved per claim) and is recommended for the next phase with DEV parity validation.
2. **C2 Classification Simplification:** `C2_classify` took `13.4s–37.8s` (`58–101` output tokens); deterministic keyword pre-routing or combining C1+C2 could save `1` LLM call (`~15–35s`).
3. **Evidence-Grounded Numerical Fast Path (Target `<30s`):** Feasible **only** when a single-claim query has explicit comparable quantities, unambiguous scheme + reference-date-valid C3 evidence, verified D5/D6 provenance, no unresolved D4 conflict, and `D2` produces an unambiguous `MATCH` or `MISMATCH` without needing C4 LLM matching. Must fall back to full `C4->D8` whenever any condition is unmet. Not activated in Phase 11.5.3.
4. **Configuration-Aware Caching:** `OllamaClient` isolates caches by directory (`cache/step_11_5_3_L1`, `cache/step_11_5_3_L2`); full end-to-end response caching should additionally hash corpus + `top_n_evidence` + `compact_schema` + `C4-Revised` flags.
