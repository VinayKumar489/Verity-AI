# Phase 11.5.4 — Ultra-Compact C4 Matcher Schema Specification

- **Flag:** `enable_ultra_compact_evidence_matching: bool = False` (in `verity/config.py`, `EvaluationRunConfig`, `VerificationService`, `ClaimEvidenceMatcher`).
- **Schema (`_ULTRA_COMPACT_MATCHER_JSON_SCHEMA`):**
  - Root object: `{"m": [ ... ]}`
  - Each item: `{"i": <int evidence index>, "r": "S"|"C"|"P"|"N"|"I", "c": <float 0..1>}`
  - Relationship mapping (`_ULTRA_REL_MAP`): `S -> SUPPORTS`, `C -> CONTRADICTS`, `P -> PARTIALLY_SUPPORTED`, `N -> NOT_RELEVANT`, `I -> INSUFFICIENT_EVIDENCE`.
- **Deterministic Rationale Reconstruction:** `_build_matches` populates `rationale = f"Ultra-compact match: {rel.value} (idx={idx}, conf={conf:.2f})"` without LLM prose generation.
- **Observed Token Reduction:** Cut C4 output tokens from `430–442` tokens/claim (`L2`) down to `47–50` tokens/claim (`L4`, ~89% reduction).
