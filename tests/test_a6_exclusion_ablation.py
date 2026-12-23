"""
tests/test_a6_exclusion_ablation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Focused unit and regression tests for Step 9.2.11.2:
Controlled A6 Condition-Specific Exclusion Precedence Ablation.
"""
from __future__ import annotations

import pytest
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.retrieval.ranker import RankedEvidence, RankedEvidenceSet
from verity.verification.consistency import ComparisonStatus, ConsistencyResult, FactComparison
from verity.verification.final_decision import (
    DecisionCategory,
    DecisionConfig,
    DecisionReason,
    EligibleEvidence,
    EvidenceAwareDecisionEngine,
)


def _make_eligible_evidence(
    evidence_id: str,
    doc_title: str = "Guidelines",
    source_id: str = "src-01",
    authority_tier: int = 1,
    is_eligible: bool = True,
    relationship: str = "supports",
) -> EligibleEvidence:
    return EligibleEvidence(
        evidence_id=evidence_id,
        chunk_id=f"chk-{evidence_id}",
        source_id=source_id,
        doc_title=doc_title,
        authority_tier=authority_tier,
        reliability_score=0.95,
        relationship=relationship,
        similarity_score=0.85,
        ranking_score=0.88,
        temporal_status="VALID_AT_REFERENCE_DATE",
        integrity_status="MATCH",
        evidence_text="Sample official text",
        start_page=1,
        end_page=1,
        source_url="https://gov.in/doc",
        published_date="2022-01-01",
        effective_date="2022-01-01",
        version_label="1.0",
        is_external=False,
        is_eligible=is_eligible,
        ineligibility_reasons=(),
    )


def test_default_config_invariants():
    """Verify that default production and evaluation configurations have exclusion precedence enabled (A0)."""
    d8_cfg = DecisionConfig()
    assert d8_cfg.enable_exclusion_precedence is True, "Default DecisionConfig must have enable_exclusion_precedence=True"

    runner_cfg = EvaluationRunConfig()
    assert runner_cfg.enable_exclusion_precedence is True, "Default EvaluationRunConfig must have enable_exclusion_precedence=True"


def test_a0_exclusion_precedence_triggers_contradicted():
    """Verify that under A0 (precedence=True), qualifying exclusion evidence triggers Step D.0 CONTRADICTED."""
    engine = EvidenceAwareDecisionEngine(config=DecisionConfig(enable_exclusion_precedence=True))

    ev1 = _make_eligible_evidence("ev-excl", source_id="src-guideline")
    ev2 = _make_eligible_evidence("ev-supp", source_id="src-portal", relationship="supports")

    # D2 consistency result with exclusion mismatch on ev1
    excl_comp = FactComparison(
        comparison_id="comp-1",
        claim_id="claim-1",
        evidence_id="ev-excl",
        claim_fact=None,
        evidence_fact=None,
        comparison_type="POLARITY",
        status=ComparisonStatus.MISMATCH,
        explanation="Condition-specific exclusion: distance education degrees are disqualified",
    )
    cons_res_excl = ConsistencyResult(
        claim_id="claim-1",
        evidence_id="ev-excl",
        comparisons=[excl_comp],
        matched_count=0,
        mismatched_count=1,
        ambiguous_count=0,
        missing_count=0,
        overall_status="INCONSISTENT",
    )

    # D2 consistency result with match on ev2 (affirmative general statement)
    match_comp = FactComparison(
        comparison_id="comp-2",
        claim_id="claim-1",
        evidence_id="ev-supp",
        claim_fact=None,
        evidence_fact=None,
        comparison_type="POLARITY",
        status=ComparisonStatus.MATCH,
        explanation="General eligibility criteria confirmed",
    )
    cons_res_supp = ConsistencyResult(
        claim_id="claim-1",
        evidence_id="ev-supp",
        comparisons=[match_comp],
        matched_count=1,
        mismatched_count=0,
        ambiguous_count=0,
        missing_count=0,
        overall_status="CONSISTENT",
    )

    decision = engine.decide_claim(
        claim_id="claim-1",
        claim_text="Students pursuing distance education are eligible for CSSS scholarship.",
        eligible_evidence=[ev1, ev2],
        all_evaluated_evidence=[ev1, ev2],
        consistency_results=[cons_res_excl, cons_res_supp],
    )

    assert decision.category == DecisionCategory.CONTRADICTED
    assert DecisionReason.OFFICIAL_EXCLUSION_RULE_TRIGGERED in decision.reasons
    assert decision.decision_strength >= 0.80


def test_a6_exclusion_precedence_ablated_skips_override():
    """Verify that under A6 (precedence=False), qualifying exclusion evidence does NOT trigger Step D.0 override."""
    engine = EvidenceAwareDecisionEngine(config=DecisionConfig(enable_exclusion_precedence=False))

    ev1 = _make_eligible_evidence("ev-excl", source_id="src-guideline")
    ev2 = _make_eligible_evidence("ev-supp", source_id="src-portal", relationship="supports")

    # D2 consistency result with exclusion mismatch on ev1
    excl_comp = FactComparison(
        comparison_id="comp-1",
        claim_id="claim-1",
        evidence_id="ev-excl",
        claim_fact=None,
        evidence_fact=None,
        comparison_type="POLARITY",
        status=ComparisonStatus.MISMATCH,
        explanation="Condition-specific exclusion: distance education degrees are disqualified",
    )
    cons_res_excl = ConsistencyResult(
        claim_id="claim-1",
        evidence_id="ev-excl",
        comparisons=[excl_comp],
        matched_count=0,
        mismatched_count=1,
        ambiguous_count=0,
        missing_count=0,
        overall_status="INCONSISTENT",
    )

    # D2 consistency result with match on ev2 (affirmative general statement)
    match_comp = FactComparison(
        comparison_id="comp-2",
        claim_id="claim-1",
        evidence_id="ev-supp",
        claim_fact=None,
        evidence_fact=None,
        comparison_type="POLARITY",
        status=ComparisonStatus.MATCH,
        explanation="General eligibility criteria confirmed",
    )
    cons_res_supp = ConsistencyResult(
        claim_id="claim-1",
        evidence_id="ev-supp",
        comparisons=[match_comp],
        matched_count=1,
        mismatched_count=0,
        ambiguous_count=0,
        missing_count=0,
        overall_status="CONSISTENT",
    )

    decision = engine.decide_claim(
        claim_id="claim-1",
        claim_text="Students pursuing distance education are eligible for CSSS scholarship.",
        eligible_evidence=[ev1, ev2],
        all_evaluated_evidence=[ev1, ev2],
        consistency_results=[cons_res_excl, cons_res_supp],
    )

    # Under A6, D.0 is skipped. Step D.2 or D.2b evaluates distinct sources without the statutory exclusion override
    assert DecisionReason.OFFICIAL_EXCLUSION_RULE_TRIGGERED not in decision.reasons
    # Because both contra_ids (from ev1) and supp_ids (from ev2) exist from distinct sources with matches,
    # it resolves via Step D.2 (CONFLICTING_EVIDENCE or similar) rather than dominant CONTRADICTED
    assert decision.category != DecisionCategory.CONTRADICTED


def test_a0_and_a6_identical_on_standard_supported_claim():
    """Verify that for standard non-exclusion claims, A0 and A6 produce identical results."""
    engine_a0 = EvidenceAwareDecisionEngine(config=DecisionConfig(enable_exclusion_precedence=True))
    engine_a6 = EvidenceAwareDecisionEngine(config=DecisionConfig(enable_exclusion_precedence=False))

    ev = _make_eligible_evidence("ev-supp", source_id="src-guideline", relationship="supports")
    match_comp = FactComparison(
        comparison_id="comp-1",
        claim_id="claim-2",
        evidence_id="ev-supp",
        claim_fact=None,
        evidence_fact=None,
        comparison_type="CURRENCY",
        status=ComparisonStatus.MATCH,
        explanation="Grant of Rs. 6000 matches exactly",
    )
    cons_res = ConsistencyResult(
        claim_id="claim-2",
        evidence_id="ev-supp",
        comparisons=[match_comp],
        matched_count=1,
        mismatched_count=0,
        ambiguous_count=0,
        missing_count=0,
        overall_status="CONSISTENT",
    )

    dec_a0 = engine_a0.decide_claim(
        claim_id="claim-2",
        claim_text="PM-KISAN provides Rs 6,000 per year.",
        eligible_evidence=[ev],
        all_evaluated_evidence=[ev],
        consistency_results=[cons_res],
    )
    dec_a6 = engine_a6.decide_claim(
        claim_id="claim-2",
        claim_text="PM-KISAN provides Rs 6,000 per year.",
        eligible_evidence=[ev],
        all_evaluated_evidence=[ev],
        consistency_results=[cons_res],
    )

    assert dec_a0.category == dec_a6.category == DecisionCategory.SUPPORTED
    assert dec_a0.decision_strength == dec_a6.decision_strength
    assert dec_a0.reasons == dec_a6.reasons
