# 10 — Master Error Analysis

## 1. DEV-to-TEST Gap (`B7`: `61.0%` → `33.0%`, `−28.0%`)
- **Demonstrated Contributors:**
  - `TEST` introduces `2` gold classes absent from `DEV` (`CONFLICTING_EVIDENCE`=5, `TEMPORALLY_UNDETERMINED`=4).
  - High abstention on `B7` (`17` `INSUFFICIENT_EVIDENCE` predictions on TEST vs `9` gold, suppressing `SUPPORTED` recall).
  - Traditional ML baselines (`B1–B4`) achieved higher raw accuracy (`51%–56%`) using surface `claim_text` features only, at the cost of `21–30` false `SUPPORTED` errors (`11–19` on `CONTRADICTED` claims).
- **Plausible Hypotheses (Not Independently Proven):** Semantic/distribution shift between DEV and TEST claims; lack of chunk-level retrieval relevance labels makes separating retrieval misses from NLI/C4 reasoning errors impossible without manual annotation.

## 2. Application-Level Error Findings (Phases 11.5–11.7.6)
- **Numerical Contradiction Precedence (Phase 11.5.1):** `D8` branch allowed `NOT_RELEVANT` NLI entailment to suppress a numerical contradiction in `Rs. 12,000` vs `Rs. 6,000` PM-KISAN case.
- **Historical Rule Bundling (Phase 11.7.4–11.7.6):** `PMK_CABINET_2019` Chunk 3 bundles the Feb 23, 2019 2-ha cap under `effective_date=2019-05-31`; resolved in the assistant layer via `v11.7.6` overlay.
- **Duplicate Claim Extraction (Phase 11.7.5):** `2/10` semantic duplicates from `StructuredAnswer` paragraphs/bullets; mitigated via `deduplicateHandoffStatements`.
- **C2 Batch Classification Degradation (Phase 11.7.5–11.7.6):** `10/10` claims had `classification_category=None` when batch C2 timed out/failed on CPU; D8 verdicts unaffected.
