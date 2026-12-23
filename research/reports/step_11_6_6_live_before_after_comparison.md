# Verity AI — Phase 11.6.6 Live Before-and-After Comparison

## Live Test A: PM-KISAN Eligibility (`2026-12-21`)
- **Before (Browser):** `89.8s`, `1` citation (`PMK_HOME`), focused mainly on `01-02-2019` exclusions and temporary withholding.
- **After (Phase 11.6.6):** `160.247s`, **`2` citations** (`PMK_CABINET_2019` `VALID_AT_REFERENCE_DATE` + `PMK_HOME` `TEMPORAL_UNDETERMINED`), explicitly states general landholding farmer family eligibility (`"extended to all eligible farmer families irrespective of landholding size"`), distinguishes temporary withholding pending physical verification, and introduces `0` unsupported assertions. Tradeoff: longer latency (`160.25s`) and prose formatting instead of Markdown headings.

## Live Test B: Ayushman Bharat PM-JAY Eligibility (`2024-06-01`)
- **Observed:** `0.64s` (`0` LLM calls), `generation_status="INSUFFICIENT_EVIDENCE"` — excluded `9` future-effective (`PMJAY_CABINET_2024`) and `5` cross-scheme passages.

## Live Test C: PM-KISAN Individual Bank Account Numbers (`2024-06-01`)
- **Before (Phase 11.6.5):** `HTTP 502` error.
- **After (Phase 11.6.6):** `HTTP 200` (`78.435s`), explicitly states individual bank account numbers are not publicly disclosed in the evidence, grounded in `PMK_2020_GUIDELINES` with `0` fabricated data.
