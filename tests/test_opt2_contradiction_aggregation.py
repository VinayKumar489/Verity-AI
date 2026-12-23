"""
tests/test_opt2_contradiction_aggregation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for OPT-2:
1. Evidence-grounded contradiction gating.
2. Calibrated multi-clause aggregation.
"""
import pytest
from verity.verification.final_decision import (
    ClaimDecision,
    DecisionCategory,
    DecisionConfig,
    DecisionReason,
    EvidenceAwareDecisionEngine,
)


def test_opt2_default_disabled():
    """Verify default configuration leaves OPT-2 flags disabled."""
    cfg = DecisionConfig()
    assert cfg.enable_evidence_grounded_contradiction_gating is False
    assert cfg.enable_calibrated_multiclause_aggregation is False


def test_opt2_calibrated_multiclause_aggregation():
    """Verify calibrated aggregation synthesizes >=60% supported with 0 contradictions into SUPPORTED."""
    cfg_default = DecisionConfig(enable_calibrated_multiclause_aggregation=False)
    engine_default = EvidenceAwareDecisionEngine(config=cfg_default)

    cfg_opt2 = DecisionConfig(enable_calibrated_multiclause_aggregation=True)
    engine_opt2 = EvidenceAwareDecisionEngine(config=cfg_opt2)

    # 4 supported, 1 partial out of 5 claims (80% supported, 0 contradicted)
    claims_5 = [
        ClaimDecision(
            claim_id=f"c{i}",
            claim_text=f"Claim {i}",
            category=DecisionCategory.SUPPORTED if i < 4 else DecisionCategory.PARTIALLY_SUPPORTED,
            decision_strength=0.8,
            reasons=(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,),
        )
        for i in range(5)
    ]

    # Under default: n_partial > 0 blocks SUPPORTED -> PARTIALLY_SUPPORTED
    dec_default_5 = engine_default.decide_overall(claims_5)
    assert dec_default_5.category == DecisionCategory.PARTIALLY_SUPPORTED

    # Under OPT-2: 80% supported, 0 contradicted -> synthesizes to SUPPORTED
    dec_opt2_5 = engine_opt2.decide_overall(claims_5)
    assert dec_opt2_5.category == DecisionCategory.SUPPORTED

    # 2 supported, 1 insufficient out of 3 claims (66.7% supported, 0 contradicted)
    claims_3 = [
        ClaimDecision(
            claim_id="c0",
            claim_text="Claim 0",
            category=DecisionCategory.SUPPORTED,
            decision_strength=0.8,
            reasons=(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,),
        ),
        ClaimDecision(
            claim_id="c1",
            claim_text="Claim 1",
            category=DecisionCategory.SUPPORTED,
            decision_strength=0.8,
            reasons=(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,),
        ),
        ClaimDecision(
            claim_id="c2",
            claim_text="Claim 2",
            category=DecisionCategory.INSUFFICIENT_EVIDENCE,
            decision_strength=0.3,
            reasons=(DecisionReason.NO_RELEVANT_EVIDENCE,),
        ),
    ]

    # Under default: 2/3 = 66.7% < 70% -> PARTIALLY_SUPPORTED
    dec_default_3 = engine_default.decide_overall(claims_3)
    assert dec_default_3.category == DecisionCategory.PARTIALLY_SUPPORTED

    # Under OPT-2: 66.7% >= 60% -> SUPPORTED
    dec_opt2_3 = engine_opt2.decide_overall(claims_3)
    assert dec_opt2_3.category == DecisionCategory.SUPPORTED


def test_opt2_contradiction_blocking_preserved():
    """Verify that ANY genuine contradiction strictly blocks overall SUPPORTED regardless of aggregation flag."""
    cfg_opt2 = DecisionConfig(enable_calibrated_multiclause_aggregation=True)
    engine_opt2 = EvidenceAwareDecisionEngine(config=cfg_opt2)

    # 4 supported, 1 contradicted out of 5 claims (80% supported, but 1 contradiction)
    claims = [
        ClaimDecision(
            claim_id=f"c{i}",
            claim_text=f"Claim {i}",
            category=DecisionCategory.SUPPORTED if i < 4 else DecisionCategory.CONTRADICTED,
            decision_strength=0.8,
            reasons=(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,),
        )
        for i in range(5)
    ]

    dec = engine_opt2.decide_overall(claims)
    # Must NEVER be SUPPORTED when contradiction exists
    assert dec.category != DecisionCategory.SUPPORTED
    assert dec.category == DecisionCategory.PARTIALLY_SUPPORTED

