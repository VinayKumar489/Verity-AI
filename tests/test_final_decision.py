"""
tests/test_final_decision.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive unit and integration test suite for D8: Evidence-Aware Final Decision Engine.

Validates:
- D8.1 Evidence eligibility filtering (relevance, temporal, provenance, authority).
- D8.2 Claim-level decision categorization across all 6 canonical categories.
- Step 7 temporal audit finding (future policy period yields TEMPORALLY_UNDETERMINED).
- Multi-source corroboration without double counting chunks.
- D8.3 Decision strength and transparent uncertainty metrics.
- D8.4 Evidence-linked explanation generation and citation traceability.
- Overall answer-level decision aggregation.
- VerificationService and database persistence integration.
"""
from __future__ import annotations

import uuid
from datetime import date
from unittest.mock import MagicMock

import pytest

from verity.claims.extractor import ExtractedClaim
from verity.claims.matcher import ClaimEvidenceMatch, MatchRelationship
from verity.retrieval.ranker import RankedEvidence, RankedEvidenceSet
from verity.services.schemas import VerifyRequest
from verity.services.verification_service import VerificationService
from verity.verification.consistency import (
    ComparisonStatus,
    ConsistencyResult,
    FactComparison,
)
from verity.verification.contradiction import (
    ConflictSeverity,
    ConflictType,
    ContradictionAnalysisResult,
    EvidenceConflict,
)
from verity.verification.final_decision import (
    ClaimDecision,
    DecisionCategory,
    DecisionConfig,
    DecisionEngineError,
    DecisionReason,
    EligibleEvidence,
    EvidenceAwareDecisionEngine,
    FinalDecisionResult,
    InvalidDecisionInputError,
    OverallAnswerDecision,
    get_decision_engine,
    make_final_decision,
)
from verity.verification.nli import NLILabel, NLIResult
from verity.verification.provenance import (
    DocumentIntegrityStatus,
    FreshnessStatus,
    ProvenanceValidationResult,
    SourceIdentityStatus,
    TraceabilityStatus,
)
from verity.verification.signal_aggregator import (
    ClaimEvidenceSynthesis,
    VerificationSignalBundle,
)
from verity.verification.source_reliability import (
    AuthorityTier,
    DocumentType,
    MetadataIntegrityStatus,
    ReliabilityLabel,
    SourceReliabilityResult,
)
from verity.verification.temporal import TemporalStatus, TemporalValidationResult


# ── Helpers & Fixtures ────────────────────────────────────────────────────────

def make_dummy_claim(cid: str = "claim-01", text: str = "PM-KISAN provides Rs 6000 per year.") -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=cid,
        claim_text=text,
        claim_index=0,
        original_answer=text,
        source_answer_id="ans-01",
        start_char=0,
        end_char=len(text),
    )


def make_dummy_ranked_evidence(
    claim_id: str = "claim-01",
    eid: str = "ev-01",
    chunk_id: str = "chunk-01",
    source_id: str = "pmkisan_guidelines_2019",
    doc_title: str = "PM-KISAN Operational Guidelines",
    rel: MatchRelationship = MatchRelationship.SUPPORTS,
    sim: float = 0.85,
    rank: int = 1,
    tier: int = 1,
    text: str = "Under the scheme, Rs 6000 per year is provided in three 4-monthly installments.",
    pub_date: str = "2019-02-01",
    eff_date: str = "2018-12-01",
) -> RankedEvidence:
    return RankedEvidence(
        claim_id=claim_id,
        evidence_id=eid,
        chunk_id=chunk_id,
        source_id=source_id,
        doc_title=doc_title,
        evidence_text=text,
        relationship=rel,
        similarity_score=sim,
        ranking_score=sim,
        rank=rank,
        confidence=0.90,
        authority_tier=tier,
        published_date=pub_date,
        effective_date=eff_date,
        version_label="v1.0",
        start_page=3,
        end_page=3,
    )


def make_dummy_nli(
    claim_id: str = "claim-01",
    evidence_id: str = "ev-01",
    chunk_id: str = "chunk-01",
    predicted_label: NLILabel = NLILabel.ENTAILMENT,
    entailment_score: float = 0.90,
    contradiction_score: float = 0.05,
    neutral_score: float = 0.05,
) -> NLIResult:
    return NLIResult(
        claim_id=claim_id,
        evidence_id=evidence_id,
        chunk_id=chunk_id,
        premise="Dummy official government premise.",
        hypothesis="Dummy claim hypothesis.",
        predicted_label=predicted_label,
        entailment_score=entailment_score,
        contradiction_score=contradiction_score,
        neutral_score=neutral_score,
        model_name="dummy-nli",
    )


def make_dummy_consistency(
    claim_id: str = "claim-01",
    evidence_id: str = "ev-01",
    overall_status: str = "CONSISTENT",
    comparisons: list[FactComparison] | None = None,
    matched_count: int = 1,
    mismatched_count: int = 0,
) -> ConsistencyResult:
    return ConsistencyResult(
        claim_id=claim_id,
        evidence_id=evidence_id,
        comparisons=comparisons or [],
        matched_count=matched_count,
        mismatched_count=mismatched_count,
        ambiguous_count=0,
        missing_count=0,
        overall_status=overall_status,
    )


def make_dummy_temporal(
    claim_id: str = "claim-01",
    evidence_id: str = "ev-01",
    source_id: str = "src-01",
    temporal_status: TemporalStatus = TemporalStatus.VALID_AT_REFERENCE_DATE,
    reference_date: str = "2024-01-01",
    effective_date: str = "2019-01-01",
    published_date: str = "2019-02-01",
    explanation: str = "Evidence is temporally valid.",
) -> TemporalValidationResult:
    return TemporalValidationResult(
        claim_id=claim_id,
        evidence_id=evidence_id,
        source_id=source_id,
        scheme="PM-KISAN",
        reference_date=reference_date,
        published_date=published_date,
        effective_date=effective_date,
        version_label="v1.0",
        supersedes_source_id=None,
        temporal_status=temporal_status,
        explanation=explanation,
    )


def make_dummy_provenance(
    evidence_id: str = "ev-01",
    source_id: str = "src-01",
    chunk_id: str = "chk-01",
    source_identity_status: SourceIdentityStatus = SourceIdentityStatus.VERIFIED,
    traceability_status: TraceabilityStatus = TraceabilityStatus.COMPLETE,
    document_integrity_status: DocumentIntegrityStatus = DocumentIntegrityStatus.MATCH,
    freshness_status: FreshnessStatus = FreshnessStatus.FRESH,
) -> ProvenanceValidationResult:
    return ProvenanceValidationResult(
        source_id=source_id,
        evidence_id=evidence_id,
        chunk_id=chunk_id,
        source_identity_status=source_identity_status,
        traceability_status=traceability_status,
        document_integrity_status=document_integrity_status,
        freshness_status=freshness_status,
        acquisition_age_days=10,
        source_verification_age_days=10,
        expected_fingerprint="abc",
        actual_fingerprint="abc",
        source_file="file.pdf",
        page_number=1,
        warnings=[],
        explanation="Provenance valid.",
        metadata={},
    )


# ── D8.1: Evidence Eligibility Evaluator Tests ─────────────────────────────────

class TestEvidenceEligibility:
    """Tests for D8.1 Evidence Eligibility Evaluator."""

    def test_eligible_evidence_clean_pass(self):
        engine = EvidenceAwareDecisionEngine()
        ev = make_dummy_ranked_evidence()
        temp = make_dummy_temporal(evidence_id=ev.evidence_id)
        prov = make_dummy_provenance(evidence_id=ev.evidence_id, source_id=ev.source_id)

        results = engine.evaluate_evidence_eligibility(
            ranked_evidence=[ev],
            temporal_results=[temp],
            provenance_results=[prov],
            reference_date="2024-01-01",
        )

        assert len(results) == 1
        assert results[0].is_eligible is True
        assert len(results[0].ineligibility_reasons) == 0
        assert results[0].authority_tier == 1

    def test_ineligible_due_to_future_policy_period(self):
        """Step 7 temporal audit finding: evidence not yet effective at reference date."""
        engine = EvidenceAwareDecisionEngine(DecisionConfig(allow_future_evidence=False))
        ev = make_dummy_ranked_evidence(
            eid="ev-future",
            doc_title="Cabinet approves continuation of PM-KISAN 2026-27 to 2030-31",
            pub_date="2024-06-01",
            eff_date="2026-04-01",
        )
        temp = make_dummy_temporal(
            evidence_id=ev.evidence_id,
            temporal_status=TemporalStatus.NOT_YET_EFFECTIVE,
            reference_date="2024-01-01",
            effective_date="2026-04-01",
            published_date="2024-06-01",
            explanation="Document effective date is in the future relative to reference date.",
        )

        results = engine.evaluate_evidence_eligibility(
            ranked_evidence=[ev],
            temporal_results=[temp],
            reference_date="2024-01-01",
        )

        assert len(results) == 1
        assert results[0].is_eligible is False
        assert any("not yet effective" in r for r in results[0].ineligibility_reasons)

    def test_ineligible_due_to_superseded_version(self):
        engine = EvidenceAwareDecisionEngine(DecisionConfig(allow_superseded_evidence=False))
        ev = make_dummy_ranked_evidence(eid="ev-old")
        temp = make_dummy_temporal(
            evidence_id=ev.evidence_id,
            temporal_status=TemporalStatus.SUPERSEDED,
            reference_date="2024-01-01",
            explanation="Superseded by 2023 revision.",
        )

        results = engine.evaluate_evidence_eligibility(
            ranked_evidence=[ev],
            temporal_results=[temp],
            reference_date="2024-01-01",
        )

        assert len(results) == 1
        assert results[0].is_eligible is False
        assert any("superseded" in r for r in results[0].ineligibility_reasons)

    def test_ineligible_due_to_corrupted_integrity(self):
        engine = EvidenceAwareDecisionEngine()
        ev = make_dummy_ranked_evidence(eid="ev-corrupt")
        prov = make_dummy_provenance(
            evidence_id=ev.evidence_id,
            source_id=ev.source_id,
            document_integrity_status=DocumentIntegrityStatus.MISMATCH,
        )

        results = engine.evaluate_evidence_eligibility(
            ranked_evidence=[ev],
            provenance_results=[prov],
        )

        assert len(results) == 1
        assert results[0].is_eligible is False
        assert any("integrity check failed" in r for r in results[0].ineligibility_reasons)

    def test_ineligible_due_to_low_similarity(self):
        engine = EvidenceAwareDecisionEngine(DecisionConfig(min_similarity_threshold=0.50))
        ev = make_dummy_ranked_evidence(eid="ev-low-sim", sim=0.25)

        results = engine.evaluate_evidence_eligibility(ranked_evidence=[ev])

        assert len(results) == 1
        assert results[0].is_eligible is False
        assert any("relevance" in r or "Similarity" in r for r in results[0].ineligibility_reasons)


# ── D8.2: Claim-Level Decision Categorizer Tests ──────────────────────────────

class TestClaimDecisionCategorization:
    """Tests for D8.2 claim-level categorization across all 6 canonical categories."""

    def test_supported_decision_with_nli_and_consistency(self):
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim()
        ev = make_dummy_ranked_evidence()
        nli = make_dummy_nli(
            claim_id=claim.claim_id,
            evidence_id=ev.evidence_id,
            predicted_label=NLILabel.ENTAILMENT,
            entailment_score=0.92,
            contradiction_score=0.03,
            neutral_score=0.05,
        )
        comp = FactComparison(
            comparison_id="c-01",
            claim_id=claim.claim_id,
            evidence_id=ev.evidence_id,
            comparison_type="CURRENCY",
            claim_fact=None,
            evidence_fact=None,
            status=ComparisonStatus.MATCH,
            explanation="Amount Rs 6,000 matches exactly.",
        )
        cons = make_dummy_consistency(
            claim_id=claim.claim_id,
            evidence_id=ev.evidence_id,
            overall_status="CONSISTENT",
            comparisons=[comp],
            matched_count=1,
            mismatched_count=0,
        )

        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev]),
            nli_results=[nli],
            consistency_results=[cons],
        )

        decision = engine.evaluate_bundle(bundle, reference_date="2024-01-01")

        assert decision.category == DecisionCategory.SUPPORTED
        assert DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE in decision.reasons
        assert DecisionReason.NUMERICAL_AND_RULE_CONSISTENT in decision.reasons
        assert ev.evidence_id in decision.supporting_evidence_ids
        assert len(decision.contradicting_evidence_ids) == 0
        assert decision.decision_strength >= 0.70

    def test_multi_source_corroboration_boosts_confidence(self):
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim()
        ev1 = make_dummy_ranked_evidence(eid="ev-01", source_id="src-guidelines-2019", chunk_id="chk-01")
        ev2 = make_dummy_ranked_evidence(eid="ev-02", source_id="src-pib-release-2020", chunk_id="chk-02", doc_title="PIB PM-KISAN Milestone")

        nli1 = make_dummy_nli(claim_id=claim.claim_id, evidence_id="ev-01", chunk_id="chk-01", predicted_label=NLILabel.ENTAILMENT, entailment_score=0.90)
        nli2 = make_dummy_nli(claim_id=claim.claim_id, evidence_id="ev-02", chunk_id="chk-02", predicted_label=NLILabel.ENTAILMENT, entailment_score=0.88)

        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev1, ev2]),
            nli_results=[nli1, nli2],
        )

        decision = engine.evaluate_bundle(bundle)

        assert decision.category == DecisionCategory.SUPPORTED
        assert DecisionReason.MULTI_SOURCE_CORROBORATION in decision.reasons
        assert len(decision.supporting_evidence_ids) == 2
        assert decision.decision_strength >= 0.85

    def test_multiple_chunks_from_same_source_deduplicated(self):
        """Two chunks from the same document must not trigger MULTI_SOURCE_CORROBORATION."""
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim()
        ev1 = make_dummy_ranked_evidence(eid="ev-01", source_id="same-src", chunk_id="chk-01")
        ev2 = make_dummy_ranked_evidence(eid="ev-02", source_id="same-src", chunk_id="chk-02")

        nli1 = make_dummy_nli(claim_id=claim.claim_id, evidence_id="ev-01", chunk_id="chk-01", predicted_label=NLILabel.ENTAILMENT, entailment_score=0.90)
        nli2 = make_dummy_nli(claim_id=claim.claim_id, evidence_id="ev-02", chunk_id="chk-02", predicted_label=NLILabel.ENTAILMENT, entailment_score=0.88)

        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev1, ev2]),
            nli_results=[nli1, nli2],
        )

        decision = engine.evaluate_bundle(bundle)

        assert decision.category == DecisionCategory.SUPPORTED
        assert DecisionReason.MULTI_SOURCE_CORROBORATION not in decision.reasons

    def test_contradicted_decision_via_nli(self):
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim(text="PM-KISAN provides Rs 12000 per year.")
        ev = make_dummy_ranked_evidence(text="Under PM-KISAN, Rs 6000 per year is given to eligible farmers.")
        nli = make_dummy_nli(
            claim_id=claim.claim_id,
            evidence_id=ev.evidence_id,
            predicted_label=NLILabel.CONTRADICTION,
            entailment_score=0.02,
            contradiction_score=0.94,
            neutral_score=0.04,
        )

        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev]),
            nli_results=[nli],
        )

        decision = engine.evaluate_bundle(bundle)

        assert decision.category == DecisionCategory.CONTRADICTED
        assert DecisionReason.DIRECT_NLI_CONTRADICTION in decision.reasons
        assert ev.evidence_id in decision.contradicting_evidence_ids

    def test_contradicted_decision_via_numerical_mismatch(self):
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim(text="PM-KISAN provides Rs 15000 per year.")
        ev = make_dummy_ranked_evidence(text="PM-KISAN provides Rs 6000 per year.")
        comp = FactComparison(
            comparison_id="c-02",
            claim_id=claim.claim_id,
            evidence_id=ev.evidence_id,
            comparison_type="CURRENCY",
            claim_fact=None,
            evidence_fact=None,
            status=ComparisonStatus.MISMATCH,
            explanation="Claim states Rs 15000, evidence states Rs 6000.",
        )
        cons = make_dummy_consistency(
            claim_id=claim.claim_id,
            evidence_id=ev.evidence_id,
            overall_status="INCONSISTENT",
            comparisons=[comp],
            matched_count=0,
            mismatched_count=1,
        )

        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev]),
            consistency_results=[cons],
        )

        decision = engine.evaluate_bundle(bundle)

        assert decision.category == DecisionCategory.CONTRADICTED
        assert DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH in decision.reasons

    def test_partially_supported_decision(self):
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim(text="PM-KISAN provides financial support but excludes large landholders.")
        ev = make_dummy_ranked_evidence(rel=MatchRelationship.PARTIALLY_SUPPORTS)

        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev]),
        )

        decision = engine.evaluate_bundle(bundle)

        assert decision.category == DecisionCategory.PARTIALLY_SUPPORTED
        assert DecisionReason.PARTIAL_PREDICATE_MATCH in decision.reasons

    def test_conflicting_evidence_from_high_severity_cross_evidence_conflict(self):
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim()
        ev1 = make_dummy_ranked_evidence(eid="ev-01", source_id="src-01")
        ev2 = make_dummy_ranked_evidence(eid="ev-02", source_id="src-02")

        conflict = EvidenceConflict(
            conflict_id="conf-01",
            claim_id=claim.claim_id,
            conflict_type=ConflictType.NUMERICAL_CONFLICT,
            severity=ConflictSeverity.HIGH,
            evidence_ids=["ev-01", "ev-02"],
            source_ids=["src-01", "src-02"],
            descriptions=["Passage A", "Passage B"],
            conflicting_values={"ev-01": 6000, "ev-02": 8000},
            reference_date="2024-01-01",
            temporal_statuses={"ev-01": "VALID_AT_REFERENCE_DATE", "ev-02": "VALID_AT_REFERENCE_DATE"},
            explanation="Source A specifies Rs 6,000 while Source B specifies Rs 8,000 for the same period.",
        )
        contra_res = ContradictionAnalysisResult(
            claim_id=claim.claim_id,
            conflicts=[conflict],
            conflict_count=1,
            unresolved_count=1,
            analysis_status="CONFLICTS_DETECTED",
            evidence_ids=["ev-01", "ev-02"],
        )

        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev1, ev2]),
            contradiction_result=contra_res,
        )

        decision = engine.evaluate_bundle(bundle)

        assert decision.category == DecisionCategory.CONFLICTING_EVIDENCE
        assert DecisionReason.SOURCE_CONFLICT_UNRESOLVED in decision.reasons
        assert DecisionReason.HIGH_SEVERITY_CONTRADICTION in decision.reasons
        assert len(decision.unresolved_conflicts) > 0

    def test_temporally_undetermined_when_all_evidence_future_dated(self):
        """Step 7 temporal audit verification: future document evaluated against past date."""
        engine = EvidenceAwareDecisionEngine(DecisionConfig(allow_future_evidence=False))
        claim = make_dummy_claim(text="PM-KISAN continues through 2030-31.")
        ev = make_dummy_ranked_evidence(
            eid="ev-future-doc",
            doc_title="Cabinet approves continuation of PM-KISAN from 2026-27 to 2030-31",
            pub_date="2024-06-01",
            eff_date="2026-04-01",
        )
        temp = make_dummy_temporal(
            evidence_id=ev.evidence_id,
            temporal_status=TemporalStatus.NOT_YET_EFFECTIVE,
            reference_date="2024-01-01",
            effective_date="2026-04-01",
            published_date="2024-06-01",
            explanation="Policy is effective in future period 2026-31.",
        )

        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev]),
            temporal_results=[temp],
        )

        decision = engine.evaluate_bundle(bundle, reference_date="2024-01-01")

        assert decision.category == DecisionCategory.TEMPORALLY_UNDETERMINED
        assert DecisionReason.TEMPORAL_FUTURE_POLICY_PERIOD in decision.reasons
        assert len(decision.temporal_considerations) > 0

    def test_insufficient_evidence_when_zero_evidence_retrieved(self):
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim()
        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[]),
        )

        decision = engine.evaluate_bundle(bundle)

        assert decision.category == DecisionCategory.INSUFFICIENT_EVIDENCE
        assert DecisionReason.NO_RELEVANT_EVIDENCE in decision.reasons
        assert decision.decision_strength <= 0.20


# ── D8.3: Confidence and Uncertainty Metric Tests ─────────────────────────────

class TestConfidenceAndUncertainty:
    """Tests for D8.3 decision strength and transparency."""

    def test_decision_strength_bounded(self):
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim()
        ev = make_dummy_ranked_evidence()
        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev]),
        )
        decision = engine.evaluate_bundle(bundle)

        assert 0.05 <= decision.decision_strength <= 0.98

    def test_missing_signals_do_not_produce_false_confidence(self):
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim()
        ev = make_dummy_ranked_evidence(rel=MatchRelationship.SUPPORTS)
        # Bundle with None for NLI and consistency
        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev]),
            nli_results=None,
            consistency_results=[],
        )
        decision = engine.evaluate_bundle(bundle)

        assert any("NLI" in lim for lim in decision.limitations)
        assert decision.decision_strength < 0.90


# ── D8.4: Structured Explanation Generator Tests ──────────────────────────────

class TestExplanationGenerator:
    """Tests for D8.4 structured explanation generator with citations."""

    def test_explanation_contains_claim_and_category(self):
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim(text="PM-KISAN provides 6000 rupees.")
        ev = make_dummy_ranked_evidence(doc_title="PM-KISAN Operational Guidelines")
        nli = make_dummy_nli(claim_id=claim.claim_id, evidence_id=ev.evidence_id, predicted_label=NLILabel.ENTAILMENT, entailment_score=0.91)

        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev]),
            nli_results=[nli],
        )

        decision = engine.evaluate_bundle(bundle)

        assert "SUPPORTED" in decision.explanation
        assert "PM-KISAN provides 6000 rupees" in decision.explanation
        assert "PM-KISAN Operational Guidelines" in decision.explanation
        assert len(decision.key_quotes) > 0

    def test_explanation_cites_contradicting_sources_when_refuted(self):
        engine = EvidenceAwareDecisionEngine()
        claim = make_dummy_claim(text="PM-KISAN gives Rs 25,000.")
        ev = make_dummy_ranked_evidence(doc_title="Ministry Official Memo")
        nli = make_dummy_nli(
            claim_id=claim.claim_id,
            evidence_id=ev.evidence_id,
            predicted_label=NLILabel.CONTRADICTION,
            entailment_score=0.02,
            contradiction_score=0.95,
            neutral_score=0.03,
        )

        bundle = VerificationSignalBundle(
            claim=claim,
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            matches=[],
            ranked_evidence=RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev]),
            nli_results=[nli],
        )

        decision = engine.evaluate_bundle(bundle)

        assert "CONTRADICTED" in decision.explanation
        assert "Refuting sources:" in decision.explanation
        assert "Ministry Official Memo" in decision.explanation


# ── Overall Answer-Level Aggregation Tests ────────────────────────────────────

class TestOverallAnswerDecision:
    """Tests for aggregating claim decisions into an overall answer determination."""

    def test_all_supported_yields_overall_supported(self):
        engine = EvidenceAwareDecisionEngine()
        cd1 = ClaimDecision(
            claim_id="c1",
            claim_text="Claim 1",
            category=DecisionCategory.SUPPORTED,
            decision_strength=0.85,
            reasons=(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,),
        )
        cd2 = ClaimDecision(
            claim_id="c2",
            claim_text="Claim 2",
            category=DecisionCategory.SUPPORTED,
            decision_strength=0.90,
            reasons=(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,),
        )

        overall = engine.decide_overall([cd1, cd2])

        assert overall.category == DecisionCategory.SUPPORTED
        assert overall.total_claims == 2
        assert overall.claims_breakdown[DecisionCategory.SUPPORTED.value] == 2
        assert overall.decision_strength >= 0.85

    def test_mixed_supported_and_contradicted_yields_partially_supported(self):
        engine = EvidenceAwareDecisionEngine()
        cd1 = ClaimDecision(
            claim_id="c1",
            claim_text="Claim 1",
            category=DecisionCategory.SUPPORTED,
            decision_strength=0.80,
            reasons=(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,),
        )
        cd2 = ClaimDecision(
            claim_id="c2",
            claim_text="Claim 2",
            category=DecisionCategory.CONTRADICTED,
            decision_strength=0.85,
            reasons=(DecisionReason.DIRECT_NLI_CONTRADICTION,),
        )

        overall = engine.decide_overall([cd1, cd2])

        assert overall.category == DecisionCategory.PARTIALLY_SUPPORTED
        assert overall.claims_breakdown[DecisionCategory.SUPPORTED.value] == 1
        assert overall.claims_breakdown[DecisionCategory.CONTRADICTED.value] == 1

    def test_empty_claims_list_handled_safely(self):
        engine = EvidenceAwareDecisionEngine()
        overall = engine.decide_overall([])

        assert overall.category == DecisionCategory.INSUFFICIENT_EVIDENCE
        assert overall.total_claims == 0
        assert overall.decision_strength == 0.0

    def test_synthesis_combination_rules_matrix(self):
        """Test comprehensive D8 multi-claim combination rules across all categories."""
        engine = EvidenceAwareDecisionEngine()

        def make_cd(cid: str, cat: DecisionCategory) -> ClaimDecision:
            return ClaimDecision(
                claim_id=cid,
                claim_text=f"Claim {cid}",
                category=cat,
                decision_strength=0.8,
                reasons=(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,),
            )

        # 1. Supported + Temporally Undetermined -> PARTIALLY_SUPPORTED
        res1 = engine.decide_overall([
            make_cd("c1", DecisionCategory.SUPPORTED),
            make_cd("c2", DecisionCategory.TEMPORALLY_UNDETERMINED),
        ])
        assert res1.category == DecisionCategory.PARTIALLY_SUPPORTED

        # 2. Supported + Insufficient Evidence -> PARTIALLY_SUPPORTED
        res2 = engine.decide_overall([
            make_cd("c1", DecisionCategory.SUPPORTED),
            make_cd("c2", DecisionCategory.INSUFFICIENT_EVIDENCE),
        ])
        assert res2.category == DecisionCategory.PARTIALLY_SUPPORTED

        # 3. 2 Supported + 1 Conflicting Evidence (<50% conflicting) -> PARTIALLY_SUPPORTED
        res3 = engine.decide_overall([
            make_cd("c1", DecisionCategory.SUPPORTED),
            make_cd("c2", DecisionCategory.SUPPORTED),
            make_cd("c3", DecisionCategory.CONFLICTING_EVIDENCE),
        ])
        assert res3.category == DecisionCategory.PARTIALLY_SUPPORTED

        # 3b. 1 Supported + 1 Conflicting Evidence (>=50% conflicting) -> CONFLICTING_EVIDENCE
        res3b = engine.decide_overall([
            make_cd("c1", DecisionCategory.SUPPORTED),
            make_cd("c2", DecisionCategory.CONFLICTING_EVIDENCE),
        ])
        assert res3b.category == DecisionCategory.CONFLICTING_EVIDENCE

        # 4. Contradicted + Insufficient Evidence -> CONTRADICTED
        res4 = engine.decide_overall([
            make_cd("c1", DecisionCategory.CONTRADICTED),
            make_cd("c2", DecisionCategory.INSUFFICIENT_EVIDENCE),
        ])
        assert res4.category == DecisionCategory.CONTRADICTED

        # 5. All Temporally Undetermined -> TEMPORALLY_UNDETERMINED
        res5 = engine.decide_overall([
            make_cd("c1", DecisionCategory.TEMPORALLY_UNDETERMINED),
            make_cd("c2", DecisionCategory.TEMPORALLY_UNDETERMINED),
        ])
        assert res5.category == DecisionCategory.TEMPORALLY_UNDETERMINED

        # 6. Majority Conflicting -> CONFLICTING_EVIDENCE
        res6 = engine.decide_overall([
            make_cd("c1", DecisionCategory.CONFLICTING_EVIDENCE),
            make_cd("c2", DecisionCategory.CONFLICTING_EVIDENCE),
            make_cd("c3", DecisionCategory.SUPPORTED),
        ])
        assert res6.category == DecisionCategory.CONFLICTING_EVIDENCE


# ── VerificationService and Persistence Integration Tests ─────────────────────

class TestServiceAndPersistenceIntegration:
    """Tests integrating D8 into VerificationService and persistence coordinator."""

    def test_verification_service_attaches_d8_decision(self, monkeypatch):
        """End-to-end service run populates final_decision on claims and overall_decision on response."""
        service = VerificationService()

        # Mock claim extraction to return 1 claim
        claim = make_dummy_claim(cid="c-test", text="PM-KISAN provides Rs 6,000 annually.")
        monkeypatch.setattr(service.claim_extractor, "extract", lambda answer, source_answer_id: [claim])

        # Mock claim classification
        mock_class = MagicMock()
        mock_class.claim_id = claim.claim_id
        mock_class.primary_category.value = "BENEFIT_AMOUNT"
        mock_class.secondary_categories = []
        mock_class.confidence = 0.95
        mock_class.rationale = "Test rationale"
        monkeypatch.setattr(service.claim_classifier, "classify_claims", lambda claims: [mock_class])

        # Mock retrieval with 1 valid official evidence passage
        ev = make_dummy_ranked_evidence(claim_id=claim.claim_id, eid="ev-test", text="Under PM-KISAN, Rs 6000 is transferred annually.")
        monkeypatch.setattr(service.evidence_retriever, "retrieve_evidence", lambda claim, scheme: [ev])
        monkeypatch.setattr(service.claim_matcher, "match", lambda claim, evidence: [ev])
        monkeypatch.setattr(service.evidence_ranker, "rank_evidence", lambda matches: RankedEvidenceSet(claim_id=claim.claim_id, ranked_evidence=[ev]))

        # Mock NLI entailment
        nli = make_dummy_nli(claim_id=claim.claim_id, evidence_id=ev.evidence_id, predicted_label=NLILabel.ENTAILMENT, entailment_score=0.92, contradiction_score=0.03, neutral_score=0.05)
        monkeypatch.setattr(service.nli_verifier, "verify_evidence", lambda claim, evidence: [nli])

        resp = service.verify_answer(
            answer="PM-KISAN provides Rs 6,000 annually.",
            scheme="PM-KISAN",
            reference_date="2024-01-01",
            persist=False,
        )

        assert resp.status == "COMPLETED"
        assert resp.claim_count == 1
        claim_res = resp.claims[0]
        assert claim_res.final_decision is not None
        assert claim_res.final_decision.category == DecisionCategory.SUPPORTED.value
        assert claim_res.final_decision.decision_strength >= 0.70
        assert resp.overall_decision is not None
        assert resp.overall_decision.category == DecisionCategory.SUPPORTED.value

    def test_persistence_coordinator_records_final_decision_signal(self):
        """Persistence coordinator records D8 as a VerificationSignal."""
        pytest.importorskip("sqlalchemy")
        from verity.services.persistence_coordinator import VerificationPersistenceCoordinator
        from verity.services.schemas import ClaimDecisionSummary, ClaimVerificationResult, VerifyResponse

        coord = VerificationPersistenceCoordinator()

        mock_session = MagicMock()
        mock_s_repo = MagicMock()

        # Build response with final decision
        fd = ClaimDecisionSummary(
            category="SUPPORTED",
            decision_strength=0.88,
            reasons=["corroborated_by_official_source"],
            supporting_evidence_ids=["ev-1"],
            explanation="Corroborated by official document.",
        )
        claim_res = ClaimVerificationResult(
            claim_id="c-01",
            claim_text="Test claim",
            claim_index=0,
            status="COMPLETED",
            final_decision=fd,
        )

        coord._persist_claim_signals(
            claim_res=claim_res,
            claim_id=uuid.uuid4(),
            s_repo=mock_s_repo,
        )

        # Check that signal with name FINAL_DECISION was created
        calls = [c for c in mock_s_repo.create.call_args_list if c.kwargs.get("signal_name") == "FINAL_DECISION"]
        assert len(calls) == 1
        assert calls[0].kwargs["signal_status"] == "SUPPORTED"
        assert calls[0].kwargs["confidence"] == 0.88
        assert calls[0].kwargs["explanation"] == "Corroborated by official document."


class TestStructuralEvidenceMatchingAndIntegrity:
    """Step 9.2.9.9 Unit Tests: Structural claim verification and evidence matching integrity."""

    def test_broad_structural_claim_not_supported_by_single_component_evidence(self):
        """A multi-component claim with only partial evidence must be PARTIALLY_SUPPORTED, not SUPPORTED."""
        engine = EvidenceAwareDecisionEngine()
        ev_item = EligibleEvidence(
            evidence_id="ev-1",
            chunk_id="chunk-1",
            source_id="PMAYU_2021",
            doc_title="PMAY-U Guidelines",
            authority_tier=1,
            reliability_score=0.9,
            relationship="partially_supports",
            similarity_score=0.88,
            ranking_score=0.88,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="In-situ Slum Redevelopment is one of the verticals.",
        )

        decision = engine.decide_claim(
            claim_id="c-multi",
            claim_text="The Mission consists of four distinct verticals: ISSR, CLSS, AHP, and BLC.",
            eligible_evidence=[ev_item],
            all_evaluated_evidence=[ev_item],
            reference_date="2022-01-01",
        )

        assert decision.category == DecisionCategory.PARTIALLY_SUPPORTED
        assert DecisionReason.PARTIAL_PREDICATE_MATCH in decision.reasons

    def test_full_support_assigned_when_all_components_covered(self):
        """Full SUPPORTED verdict assigned when evidence fully corroborates all components."""
        engine = EvidenceAwareDecisionEngine()
        ev_item = EligibleEvidence(
            evidence_id="ev-full",
            chunk_id="chunk-full",
            source_id="PMAYU_2021",
            doc_title="PMAY-U Guidelines",
            authority_tier=1,
            reliability_score=0.95,
            relationship="supports",
            similarity_score=0.91,
            ranking_score=0.91,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="The Mission will be implemented through four verticals: ISSR, CLSS, AHP, and BLC.",
        )

        decision = engine.decide_claim(
            claim_id="c-multi",
            claim_text="The Mission consists of four distinct verticals: ISSR, CLSS, AHP, and BLC.",
            eligible_evidence=[ev_item],
            all_evaluated_evidence=[ev_item],
            reference_date="2022-01-01",
        )

        assert decision.category == DecisionCategory.SUPPORTED
        assert DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE in decision.reasons

    def test_unrelated_passages_not_treated_as_supporting_evidence(self):
        """Unrelated passages below relevance threshold are marked ineligible."""
        engine = EvidenceAwareDecisionEngine(DecisionConfig(min_similarity_threshold=0.65))
        ev_item = RankedEvidence(
            claim_id="c-1",
            evidence_id="ev-unrelated",
            chunk_id="chunk-unrel",
            rank=1,
            ranking_score=0.42,
            relationship=MatchRelationship.NOT_RELEVANT,
            similarity_score=0.42,
            confidence=0.5,
            evidence_text="Irrelevant text about civic parks.",
            source_id="SRC_PARKS",
        )

        evaluated = engine.evaluate_evidence_eligibility([ev_item], reference_date="2022-01-01")
        eligible = [e for e in evaluated if e.is_eligible]
        assert len(eligible) == 0

    def test_genuine_contradictions_remain_detectable(self):
        """Contradicting official evidence refutes the claim even if other chunks are partially matching."""
        engine = EvidenceAwareDecisionEngine()
        ev_contra = EligibleEvidence(
            evidence_id="ev-contra",
            chunk_id="chunk-c",
            source_id="GAZETTE_1",
            doc_title="Official Gazette",
            authority_tier=1,
            reliability_score=0.95,
            relationship="contradicts",
            similarity_score=0.89,
            ranking_score=0.89,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="Houses must have carpet area up to 30 sq meters.",
        )

        decision = engine.decide_claim(
            claim_id="c-contra",
            claim_text="EWS houses must have a minimum carpet area of 200 square meters.",
            eligible_evidence=[ev_contra],
            all_evaluated_evidence=[ev_contra],
            reference_date="2022-01-01",
        )

        assert decision.category == DecisionCategory.CONTRADICTED

    def test_temporal_validation_independent_of_similarity(self):
        """High similarity score cannot bypass temporal ineligibility."""
        engine = EvidenceAwareDecisionEngine()
        ev_future = EligibleEvidence(
            evidence_id="ev-future",
            chunk_id="chunk-f",
            source_id="PMAYU_2026",
            doc_title="PMAY-U 2026 Future Document",
            authority_tier=1,
            reliability_score=0.95,
            relationship="supports",
            similarity_score=0.99,  # Extremely high similarity
            ranking_score=0.99,
            temporal_status="NOT_YET_EFFECTIVE",  # Future-dated policy
            integrity_status="MATCH",
            evidence_text="Future housing rules.",
        )

        decision = engine.decide_claim(
            claim_id="c-temp",
            claim_text="Housing assistance rule in 2022.",
            eligible_evidence=[],  # Filtered out by eligibility gate
            all_evaluated_evidence=[ev_future],
            reference_date="2022-01-01",
        )

        assert decision.category == DecisionCategory.TEMPORALLY_UNDETERMINED
        assert DecisionReason.ALL_EVIDENCE_INELIGIBLE in decision.reasons


class TestPhaseAwareFinalDecisionRemediation:
    """Step 9.2.10.4 regression tests for D8 final decision remediation."""

    def test_same_source_differing_clauses_does_not_trigger_conflicting_evidence(self):
        """
        When chunks from the same document contain corroborating evidence alongside
        other provisions (e.g. AHP Central Assistance ₹1.5 lakh vs MIG loan ₹12 lakh in BENCH-PMA-009),
        D8 must NOT collapse into CONFLICTING_EVIDENCE when supporting and contradicting sources are identical.
        """
        engine = EvidenceAwareDecisionEngine()

        ev1 = EligibleEvidence(
            evidence_id="ev-1",
            chunk_id="chk-1",
            source_id="PMAYU_2021_GUIDELINES",
            doc_title="PMAY-U Scheme Guidelines 2021",
            authority_tier=1,
            reliability_score=0.95,
            relationship="supports",
            similarity_score=0.88,
            ranking_score=0.88,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="Central Assistance of Rs. 1.5 lakh per EWS house under AHP projects.",
        )
        ev2 = EligibleEvidence(
            evidence_id="ev-2",
            chunk_id="chk-2",
            source_id="PMAYU_2021_GUIDELINES",
            doc_title="PMAY-U Scheme Guidelines 2021",
            authority_tier=1,
            reliability_score=0.95,
            relationship="contradicts",  # Mismatched clause from different section
            similarity_score=0.72,
            ranking_score=0.72,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="Loan up to Rs. 12 lakh with interest subsidy of 4% for MIG-II.",
        )

        nli1 = make_dummy_nli(
            claim_id="c-ahp",
            evidence_id="ev-1",
            chunk_id="chk-1",
            predicted_label=NLILabel.ENTAILMENT,
            entailment_score=0.92,
        )

        cd = engine.decide_claim(
            claim_id="c-ahp",
            claim_text="Central Assistance of Rs. 1.5 lakh per EWS house is provided under AHP.",
            eligible_evidence=[ev1, ev2],
            all_evaluated_evidence=[ev1, ev2],
            nli_results=[nli1],
            reference_date="2024-01-01",
        )

        assert cd.category == DecisionCategory.SUPPORTED
        assert DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE in cd.reasons
        assert DecisionReason.SOURCE_CONFLICT_UNRESOLVED not in cd.reasons

    def test_direct_refutation_dominates_over_generic_background_support(self):
        """
        In claims like BENCH-JAY-004 where seniors 70+ top-up cannot be shared with under-70s,
        a direct NLI contradiction specifically refuting the claim premise dominates over
        generic background support text.
        """
        engine = EvidenceAwareDecisionEngine()

        ev_bg = EligibleEvidence(
            evidence_id="ev-bg",
            chunk_id="chk-bg",
            source_id="PMJAY_POLICY_OVERVIEW",
            doc_title="PM-JAY General Overview",
            authority_tier=1,
            reliability_score=0.90,
            relationship="supports",
            similarity_score=0.82,
            ranking_score=0.82,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="Ayushman Bharat PM-JAY provides health cover up to Rs. 5 lakh per family.",
        )
        ev_rule = EligibleEvidence(
            evidence_id="ev-rule",
            chunk_id="chk-rule",
            source_id="PMJAY_70_PLUS_CABINET_NOTE",
            doc_title="PM-JAY Senior Citizens Guidelines",
            authority_tier=1,
            reliability_score=0.95,
            relationship="contradicts",
            similarity_score=0.90,
            ranking_score=0.90,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="The top-up cover for senior citizens aged 70 and above cannot be shared with other family members below 70.",
        )

        nli_rule = make_dummy_nli(
            claim_id="c-seniors",
            evidence_id="ev-rule",
            chunk_id="chk-rule",
            predicted_label=NLILabel.CONTRADICTION,
            contradiction_score=0.95,
        )

        cd = engine.decide_claim(
            claim_id="c-seniors",
            claim_text="Seniors aged 70 and above can share their Rs. 5 lakh cover with family members below 70.",
            eligible_evidence=[ev_bg, ev_rule],
            all_evaluated_evidence=[ev_bg, ev_rule],
            nli_results=[nli_rule],
            reference_date="2024-10-01",
        )

        assert cd.category == DecisionCategory.CONTRADICTED
        assert DecisionReason.DIRECT_NLI_CONTRADICTION in cd.reasons
        assert DecisionReason.SOURCE_CONFLICT_UNRESOLVED not in cd.reasons

    def test_undated_portal_page_does_not_manufacture_conflict_against_guidelines(self):
        """Generic undated portal listing (NSP_ALL_SCHEMES) does not trigger CONFLICTING_EVIDENCE against official guidelines."""
        engine = EvidenceAwareDecisionEngine()

        ev_guide = EligibleEvidence(
            evidence_id="ev-guide",
            chunk_id="chk-guide",
            source_id="CSSS_GUIDELINES_2019",
            doc_title="Guidelines for Central Sector Scheme of Scholarship",
            authority_tier=1,
            reliability_score=0.98,
            relationship="supports",
            similarity_score=0.92,
            ranking_score=0.92,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="Scholarship quota is distributed between Science, Commerce and Humanities in ratio 3:2:1.",
            published_date="2019-07-01",
            effective_date="2019-07-01",
        )

        ev_portal = EligibleEvidence(
            evidence_id="ev-portal",
            chunk_id="chk-portal",
            source_id="NSP_ALL_SCHEMES",
            doc_title="National Scholarship Portal - schemes listing",
            authority_tier=1,
            reliability_score=0.90,
            relationship="contradicts",
            similarity_score=0.75,
            ranking_score=0.75,
            temporal_status="TEMPORAL_UNDETERMINED",
            integrity_status="MATCH",
            evidence_text="General portal guidelines and technical helpdesk information.",
            published_date=None,
            effective_date=None,
        )

        nli_portal = make_dummy_nli(
            claim_id="c-stream",
            evidence_id="ev-portal",
            chunk_id="chk-portal",
            predicted_label=NLILabel.CONTRADICTION,
            contradiction_score=0.80,
        )

        cd = engine.decide_claim(
            claim_id="c-stream",
            claim_text="The quota is distributed between Science, Commerce, and Humanities in ratio 3:2:1.",
            eligible_evidence=[ev_guide, ev_portal],
            all_evaluated_evidence=[ev_guide, ev_portal],
            nli_results=[nli_portal],
            reference_date="2024-01-01",
        )

        # The undated portal page must NOT override official scheme guidelines or produce CONFLICTING_EVIDENCE
        assert cd.category == DecisionCategory.SUPPORTED
        assert DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE in cd.reasons

    def test_verified_numerical_match_prevents_false_nli_contradiction(self):
        """Exact numerical match (Rs. 1,600) prevents an erroneous NLI contradiction from declaring CONTRADICTED."""
        engine = EvidenceAwareDecisionEngine()

        ev_pmuy = EligibleEvidence(
            evidence_id="ev-pmuy",
            chunk_id="chk-pmuy",
            source_id="PMUY_FAQ",
            doc_title="PMUY FAQ",
            authority_tier=1,
            reliability_score=0.95,
            relationship="supports",
            similarity_score=0.90,
            ranking_score=0.90,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="Financial assistance provided by Government of India is Rs. 1600 per connection.",
            effective_date="2021-08-10",
        )

        from verity.verification.consistency import ConsistencyResult, FactComparison, ComparisonStatus
        from verity.verification.fact_extractor import Fact, FactType

        cf = Fact(fact_id="f1", fact_type=FactType.CURRENCY, original_text="Rs. 1,600", normalized_value=1600.0, normalized_unit="INR")
        ef = Fact(fact_id="f2", fact_type=FactType.CURRENCY, original_text="Rs. 1600", normalized_value=1600.0, normalized_unit="INR")
        comp = FactComparison(
            comparison_id="cmp-1",
            claim_id="c-num",
            evidence_id="ev-pmuy",
            claim_fact=cf,
            evidence_fact=ef,
            comparison_type="CURRENCY",
            status=ComparisonStatus.MATCH,
            explanation="Monetary amounts match: Rs. 1,600 agrees with Rs. 1600.",
        )
        cons = ConsistencyResult(
            claim_id="c-num",
            evidence_id="ev-pmuy",
            overall_status="CONSISTENT",
            matched_count=1,
            mismatched_count=0,
            ambiguous_count=0,
            missing_count=0,
            comparisons=[comp],
        )

        # Suppose noisy NLI predicted contradiction on this chunk
        nli_noise = make_dummy_nli(
            claim_id="c-num",
            evidence_id="ev-pmuy",
            chunk_id="chk-pmuy",
            predicted_label=NLILabel.CONTRADICTION,
            contradiction_score=0.85,
        )

        cd = engine.decide_claim(
            claim_id="c-num",
            claim_text="The Central Government provides financial assistance of Rs. 1,600 per connection.",
            eligible_evidence=[ev_pmuy],
            all_evaluated_evidence=[ev_pmuy],
            nli_results=[nli_noise],
            consistency_results=[cons],
            reference_date="2024-01-01",
        )

        # Verified numerical consistency must prevent false CONTRADICTED verdict
        assert cd.category == DecisionCategory.SUPPORTED
        assert DecisionReason.NUMERICAL_AND_RULE_CONSISTENT in cd.reasons


class TestExclusionPrecedenceAndMultiPassageAggregation:
    """
    Tests for Step 9.2.10.6: Condition-Specific Exclusion Precedence and Multi-Passage Aggregation.
    """

    def test_condition_specific_exclusion_refutes_affirmative_claim(self) -> None:
        engine = EvidenceAwareDecisionEngine()
        ev = EligibleEvidence(
            evidence_id="ev-csss-excl",
            chunk_id="chk-csss-excl",
            source_id="src-csss-guidelines",
            doc_title="Guidelines for Central Sector Scheme of Scholarship (July 2019)",
            authority_tier=1,
            reliability_score=0.95,
            relationship="contradicts",
            similarity_score=0.88,
            ranking_score=0.88,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="(not correspondence or distance mode) in Colleges/Institutions recognized by AICTE, UGC Act, 1956... are eligible under the scheme.",
        )
        from verity.verification.consistency import check_consistency
        cons = check_consistency(
            claim="Students pursuing correspondence courses or distance-education degrees are eligible for the CSSS scholarship.",
            evidence=ev,
        )

        cd = engine.decide_claim(
            claim_id="c-csss-excl",
            claim_text="Students pursuing correspondence courses or distance-education degrees are eligible for the CSSS scholarship.",
            eligible_evidence=[ev],
            all_evaluated_evidence=[ev],
            consistency_results=[cons],
            reference_date="2025-06-01",
        )
        assert cd.category == DecisionCategory.CONTRADICTED
        assert DecisionReason.OFFICIAL_EXCLUSION_RULE_TRIGGERED in cd.reasons

    def test_senior_citizen_non_shareable_exclusion(self) -> None:
        engine = EvidenceAwareDecisionEngine()
        ev = EligibleEvidence(
            evidence_id="ev-jay-excl",
            chunk_id="chk-jay-excl",
            source_id="src-jay-pib",
            doc_title="Cabinet approves health coverage for senior citizens 70+ under AB PM-JAY",
            authority_tier=1,
            reliability_score=0.95,
            relationship="contradicts",
            similarity_score=0.92,
            ranking_score=0.92,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="Senior citizens aged 70 and above will get an additional top-up cover upto Rs. 5 lakh per year for themselves (which they do not have to share with the other members of the family who are below the age of 70 years).",
        )
        from verity.verification.consistency import check_consistency
        cons = check_consistency(
            claim="Senior citizens aged 70 and above must share their Rs. 5 lakh additional top-up cover with all family members under 70 years of age.",
            evidence=ev,
        )

        cd = engine.decide_claim(
            claim_id="c-jay-excl",
            claim_text="Senior citizens aged 70 and above must share their Rs. 5 lakh additional top-up cover with all family members under 70 years of age.",
            eligible_evidence=[ev],
            all_evaluated_evidence=[ev],
            consistency_results=[cons],
            reference_date="2024-10-01",
        )
        assert cd.category == DecisionCategory.CONTRADICTED
        assert DecisionReason.OFFICIAL_EXCLUSION_RULE_TRIGGERED in cd.reasons

    def test_exclusion_for_different_population_does_not_refute_general_claim(self) -> None:
        engine = EvidenceAwareDecisionEngine()
        ev = EligibleEvidence(
            evidence_id="ev-pmk-gen",
            chunk_id="chk-pmk-gen",
            source_id="src-pmk-guide",
            doc_title="PM-KISAN Operational Guidelines",
            authority_tier=1,
            reliability_score=0.95,
            relationship="supports",
            similarity_score=0.85,
            ranking_score=0.85,
            temporal_status="VALID_AT_REFERENCE_DATE",
            integrity_status="MATCH",
            evidence_text="Under PM-KISAN, eligible landholder farmer families receive a financial benefit of Rs. 6,000 per year. The following categories of higher economic status shall not be eligible: All Institutional Landholders.",
        )
        from verity.verification.consistency import check_consistency
        cons = check_consistency(
            claim="Under PM-KISAN, eligible landholder farmer families receive a financial benefit of Rs. 6,000 per year.",
            evidence=ev.evidence_text,
        )

        cd = engine.decide_claim(
            claim_id="c-pmk-gen",
            claim_text="Under PM-KISAN, eligible landholder farmer families receive a financial benefit of Rs. 6,000 per year.",
            eligible_evidence=[ev],
            all_evaluated_evidence=[ev],
            consistency_results=[cons],
            reference_date="2024-03-01",
        )
        assert cd.category == DecisionCategory.SUPPORTED
        assert DecisionReason.OFFICIAL_EXCLUSION_RULE_TRIGGERED not in cd.reasons

    def test_multi_passage_complementary_subclaims_corroboration(self) -> None:
        engine = EvidenceAwareDecisionEngine()
        # 4 subclaims: 3 supported across passages, 1 insufficient evidence, 0 contradicted
        cd1 = ClaimDecision(
            claim_id="c1", claim_text="Clause 1", category=DecisionCategory.SUPPORTED,
            decision_strength=0.85, reasons=(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,)
        )
        cd2 = ClaimDecision(
            claim_id="c2", claim_text="Clause 2", category=DecisionCategory.SUPPORTED,
            decision_strength=0.80, reasons=(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,)
        )
        cd3 = ClaimDecision(
            claim_id="c3", claim_text="Clause 3", category=DecisionCategory.SUPPORTED,
            decision_strength=0.82, reasons=(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,)
        )
        cd4 = ClaimDecision(
            claim_id="c4", claim_text="Clause 4", category=DecisionCategory.INSUFFICIENT_EVIDENCE,
            decision_strength=0.30, reasons=(DecisionReason.NO_RELEVANT_EVIDENCE,)
        )
        overall = engine.decide_overall([cd1, cd2, cd3, cd4])
        assert overall.category == DecisionCategory.SUPPORTED
        assert overall.total_claims == 4
        assert overall.claims_breakdown[DecisionCategory.SUPPORTED.value] == 3


