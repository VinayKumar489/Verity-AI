# Step 11.5.2 — Runtime Profile Reconciliation

## Root Cause of Live vs. Research Profile Divergence
- **Historical C4 Research Profile (`eval_runner.py:110-122`):** Explicitly passed `default_top_k=3` (`top_n_evidence=3`) to `EvidenceRetriever` and `compact_schema=True` to `ClaimEvidenceMatcher`.
- **Live Application Default (`configs/default.yaml` & `verification_service.py`):** Used `vector_store.default_top_k=5` and `ClaimEvidenceMatcher(compact_schema=False)`, causing C4 to evaluate 5 passages with verbose JSON (`640` output tokens, `254.15s` on CPU).

## Reconciliation Implemented
- Added `EvidenceConfig.compact_schema: bool = False` in [verity/config.py](file:///d:/Verity%20AI/verity/config.py) and `matcher_compact_schema` / `top_n_evidence` constructor overrides in [verity/services/verification_service.py](file:///d:/Verity%20AI/verity/services/verification_service.py).
- Preserved default production settings (`5` passages, `compact_schema=False`) until Phase 11.5.3 controlled validation; enabled explicit opt-in selection of `C4-Research` (`top_n_evidence=3, compact_schema=True`) and `C4-Revised`.
