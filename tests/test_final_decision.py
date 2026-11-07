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
