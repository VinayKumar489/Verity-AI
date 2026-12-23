# Verity AI — Phase 11.5.5.1 Bounded Recovery & Fallback Specification

- **Flag:** `enable_ultra_compact_reliability_recovery: bool = False` (enabled in `L6` and `L7`).
- **Behavioral Invariance:** Initial ultra-compact prompt/schema remain unchanged, guaranteeing identical outputs on all 90 previously valid DEV cases.
- **Recovery Sequence:** (1) Ultra-compact match -> (2) Strict finite `[0.0, 1.0]` & index/relationship validation -> (3) At most 1 bounded repair call using `_ULTRA_COMPACT_REPAIR_JSON_SCHEMA` (`minimum: 0.0, maximum: 1.0`) -> (4) Canonical compact matcher fallback (`_COMPACT_MATCHER_JSON_SCHEMA`) -> (5) Explicit error if fallback fails (never clamps `2.0 -> 1.0` or fabricates).
