# Phase 11.8.13 — Source Independence Correction

Implemented publishing-authority-aware corroboration in [final_decision.py](file:///D:/Verity%20AI/verity/verification/final_decision.py) (`DecisionConfig.use_authority_aware_corroboration: bool = False`, enabled `True` only in `EXT-OFFICIAL-V1`):
- `EligibleEvidence` now carries `content_hash`.
- `_resolve_publishing_authority_key` normalizes structured title publisher segments (`Title | Publisher | India`) and canonical hostnames (`www.` stripped) so same-authority mirrors (e.g., `msme.maharashtra.gov.in` + `s3fd5a3f16c2001a93d9d64a1ec1d6196e.s3waas.gov.in` sharing `Commissionerate of MSME, Maharashtra`) collapse to **1** publishing authority, while distinct `s3waas.gov.in` publishers remain independent.
- Identical documents (`content_hash`) across different URLs collapse to **1** source, unknown publishers (`unknown_authority`) are treated conservatively, and `multi_source_corroboration` (`+0.15` / `+0.12`) is only awarded when `eff_supp_count >= 2` (or `eff_contra_count >= 2`).
- Canonical `O0` (`use_authority_aware_corroboration=False`) remains 100% unchanged.
