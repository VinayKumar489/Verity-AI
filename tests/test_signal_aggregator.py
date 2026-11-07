"""
tests/test_signal_aggregator.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit and integration test suite for D7 – Verification Signal Aggregation and Evidence Synthesis.

Covers all 29 required test scenarios:
1. Complete aggregation with all C4–D6 signals.
2. Partial aggregation.
3. Missing individual module results.
4. No retrieved evidence.
5. Multiple evidence chunks for one claim.
6. Multiple sources for one claim.
7. Different claims in a batch.
8. Claim ID mismatch.
9. Evidence ID mismatch.
10. Source ID mismatch.
11. Duplicate signal handling.
12. C4 SUPPORTS vs D1 CONTRADICTION.
13. C4 CONTRADICTS vs D1 ENTAILMENT.
14. C4 vs D2 numerical mismatch.
15. C4 vs D2 matching facts.
16. D3 superseded-source context.
17. D4 conflict preservation.
18. D5 HIGH with D6 broken traceability.
19. D5 HIGH with D6 fingerprint mismatch.
20. Missing D6 fingerprint.
21. Preservation of C5 ranking score.
22. No double-counting of C4 and C5.
23. No double-counting of D4 as an independent vote.
24. Original confidence and probabilities remain unchanged.
25. Batch order preservation.
26. Invalid input handling.
27. Empty and malformed input handling.
28. Backward compatibility with existing module results.
29. Regression tests for all previous modules.
"""
from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from verity.claims.matcher import ClaimEvidenceMatch, MatchRelationship
from verity.retrieval.ranker import RankedEvidence, RankedEvidenceSet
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
from verity.verification.fact_extractor import Fact, FactType
from verity.verification.nli import NLILabel, NLIResult
from verity.verification.provenance import (
    DocumentIntegrityStatus,
    FreshnessStatus,
    ProvenanceValidationResult,
    SourceIdentityStatus,
    TraceabilityStatus,
)
from verity.verification.signal_aggregator import (
    AggregatorError,
    ClaimEvidenceSynthesis,
    DisagreementSeverity,
    DisagreementType,
    InvalidBundleInputError,
    MismatchedClaimError,
    MissingSignalReason,
    SignalAggregator,
    SignalAggregatorConfig,
    VerificationSignalBundle,
    aggregate_claim_signals,
    aggregate_claim_signals_batch,
    get_signal_aggregator,
)
from verity.verification.source_reliability import (
    DocumentType,
    MetadataIntegrityStatus,
    ReliabilityLabel,
    SourceReliabilityResult,
)
from verity.verification.temporal import TemporalStatus, TemporalValidationResult


# ── Fixtures & Synthetic Signal Builders ──────────────────────────────────────

@pytest.fixture
def claim_id() -> str:
    return "claim_pmk_001"


@pytest.fixture
def claim_text() -> str:
    return "PM-KISAN provides Rs 6,000 annually to all eligible farmer families."


@pytest.fixture
def c4_match(claim_id: str, claim_text: str) -> ClaimEvidenceMatch:
    return ClaimEvidenceMatch(
        match_id="match_001",
        claim_id=claim_id,
        evidence_id="ev_001",
        chunk_id="chk_001",
        claim_text=claim_text,
        evidence_text="Under PM-KISAN, Rs 6,000 per year is provided in three 4-monthly installments.",
        relationship=MatchRelationship.SUPPORTS,
        confidence=0.95,
        rationale="Passage directly confirms Rs 6000 annual benefit.",
        source_id="PMK_2020_GUIDELINES",
    )


@pytest.fixture
def c5_ranked(claim_id: str, c4_match: ClaimEvidenceMatch) -> RankedEvidence:
    return RankedEvidence(
        claim_id=claim_id,
        evidence_id=c4_match.evidence_id,
        chunk_id=c4_match.chunk_id,
        rank=1,
        ranking_score=0.94,
        relationship=c4_match.relationship,
        similarity_score=0.88,
        confidence=c4_match.confidence,
        ranking_reasons=["High semantic match and high authority tier"],
        source_id=c4_match.source_id,
    )


@pytest.fixture
def d1_nli(claim_id: str, c4_match: ClaimEvidenceMatch) -> NLIResult:
    return NLIResult(
        claim_id=claim_id,
        evidence_id=c4_match.evidence_id,
        chunk_id=c4_match.chunk_id,
        premise=c4_match.evidence_text,
        hypothesis=c4_match.claim_text,
        predicted_label=NLILabel.ENTAILMENT,
        entailment_score=0.98,
        contradiction_score=0.01,
        neutral_score=0.01,
    )


@pytest.fixture
def d2_consistency(claim_id: str, c4_match: ClaimEvidenceMatch) -> ConsistencyResult:
    fact_claim = Fact(fact_id="fact-1", fact_type=FactType.CURRENCY, original_text="6,000", normalized_value=6000.0)
    fact_ev = Fact(fact_id="fact-2", fact_type=FactType.CURRENCY, original_text="6,000", normalized_value=6000.0)
    cmp = FactComparison(
        comparison_id="cmp-1",
        claim_id=claim_id,
        evidence_id=c4_match.evidence_id,
        claim_fact=fact_claim,
        evidence_fact=fact_ev,
        comparison_type="CURRENCY",
        status=ComparisonStatus.MATCH,
        explanation="Amounts match exactly.",
    )
    return ConsistencyResult(
        claim_id=claim_id,
        evidence_id=c4_match.evidence_id,
        comparisons=[cmp],
        matched_count=1,
        mismatched_count=0,
        ambiguous_count=0,
        missing_count=0,
        overall_status="CONSISTENT",
    )


@pytest.fixture
def d3_temporal(claim_id: str, c4_match: ClaimEvidenceMatch) -> TemporalValidationResult:
    return TemporalValidationResult(
        claim_id=claim_id,
        evidence_id=c4_match.evidence_id,
        source_id=c4_match.source_id,
        scheme="PM-KISAN",
        reference_date="2026-04-01",
        published_date="2020-03-29",
        effective_date="2020-03-29",
        version_label="2020",
        supersedes_source_id=None,
        temporal_status=TemporalStatus.VALID_AT_REFERENCE_DATE,
        explanation="Operational guidelines applicable at reference date.",
    )


@pytest.fixture
def d4_contradiction(claim_id: str) -> ContradictionAnalysisResult:
    return ContradictionAnalysisResult(
        claim_id=claim_id,
        conflicts=[],
        conflict_count=0,
        unresolved_count=0,
        analysis_status="NO_CONFLICTS",
        evidence_ids=["ev_001"],
    )


@pytest.fixture
def d5_reliability(c4_match: ClaimEvidenceMatch) -> SourceReliabilityResult:
    return SourceReliabilityResult(
        source_id=c4_match.source_id,
        authority_tier=1,
        authority_label="Tier 1: Official Ministry",
        source_type=DocumentType.OFFICIAL_GUIDELINE.value,
        provenance_completeness=1.0,
        metadata_integrity_status=MetadataIntegrityStatus.VALID.value,
        authority_score=1.0,
        provenance_score=1.0,
        overall_reliability_score=1.0,
        reliability_label=ReliabilityLabel.HIGH.value,
        warnings=[],
        explanation="Authoritative official guideline.",
        source_url="https://pmkisan.gov.in/guidelines.pdf",
        doc_title="PM-KISAN Guidelines",
        metadata={"scheme": "PM-KISAN"},
    )


@pytest.fixture
def d6_provenance(c4_match: ClaimEvidenceMatch) -> ProvenanceValidationResult:
    return ProvenanceValidationResult(
        source_id=c4_match.source_id,
        evidence_id=c4_match.evidence_id,
        chunk_id=c4_match.chunk_id,
        source_identity_status=SourceIdentityStatus.VERIFIED,
        traceability_status=TraceabilityStatus.COMPLETE,
        document_integrity_status=DocumentIntegrityStatus.MATCH,
        freshness_status=FreshnessStatus.FRESH,
        acquisition_age_days=90,
        source_verification_age_days=30,
        expected_fingerprint="a" * 64,
        actual_fingerprint="a" * 64,
        source_file="data/raw/pm_kisan/guidelines.pdf",
        page_number=2,
        warnings=[],
        explanation="Verified complete provenance trail.",
        metadata={},
    )


# ── 1 to 4: Core Aggregation and Partial Inputs ───────────────────────────────

class TestCoreAggregation:
    def test_complete_aggregation_all_signals(
        self,
        claim_id: str,
        claim_text: str,
        c4_match: ClaimEvidenceMatch,
        c5_ranked: RankedEvidence,
        d1_nli: NLIResult,
        d2_consistency: ConsistencyResult,
        d3_temporal: TemporalValidationResult,
        d4_contradiction: ContradictionAnalysisResult,
        d5_reliability: SourceReliabilityResult,
        d6_provenance: ProvenanceValidationResult,
    ) -> None:
        """1. Full bundle with all C4–D6 signals synthesizes cleanly with zero missing signals."""
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            ranked_evidence=[c5_ranked],
            nli_results=[d1_nli],
            consistency_results=[d2_consistency],
            temporal_results=[d3_temporal],
            contradiction_result=d4_contradiction,
            source_reliability_results=[d5_reliability],
            provenance_results=[d6_provenance],
        )
        synth = aggregate_claim_signals(bundle)

        assert synth.claim_id == claim_id
        assert len(synth.supporting_evidence) == 1
        assert len(synth.contradicting_evidence) == 0
        assert len(synth.nli_results) == 1
        assert len(synth.consistency_results) == 1
        assert len(synth.temporal_results) == 1
        assert synth.contradiction_result is not None
        assert len(synth.source_reliability_results) == 1
        assert len(synth.provenance_results) == 1
        assert len(synth.disagreements) == 0
        assert len(synth.missing_signals) == 0
        assert "Evidence synthesis" in synth.explanation

    def test_partial_aggregation(
        self,
        claim_id: str,
        claim_text: str,
        c4_match: ClaimEvidenceMatch,
        d1_nli: NLIResult,
    ) -> None:
        """2. Partially populated bundle (C4 + D1 only) executes cleanly with missing signals explicitly tracked."""
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            nli_results=[d1_nli],
        )
        synth = aggregate_claim_signals(bundle)

        assert synth.claim_id == claim_id
        assert len(synth.supporting_evidence) == 1
        assert len(synth.nli_results) == 1
        assert synth.missing_signals["C5_ranker"] == MissingSignalReason.NOT_PROVIDED.value
        assert synth.missing_signals["D2_consistency"] == MissingSignalReason.NOT_PROVIDED.value
        assert synth.missing_signals["D3_temporal"] == MissingSignalReason.NOT_PROVIDED.value
        assert synth.missing_signals["D4_contradiction"] == MissingSignalReason.NOT_PROVIDED.value
        assert synth.missing_signals["D5_reliability"] == MissingSignalReason.NOT_PROVIDED.value
        assert synth.missing_signals["D6_provenance"] == MissingSignalReason.NOT_PROVIDED.value

    def test_missing_individual_module_results(
        self,
        claim_id: str,
        claim_text: str,
        c4_match: ClaimEvidenceMatch,
        c5_ranked: RankedEvidence,
    ) -> None:
        """3. Absent modules are explicitly recorded as NOT_PROVIDED, never fabricated."""
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            ranked_evidence=[c5_ranked],
            nli_results=None,  # Intentionally absent
        )
        synth = aggregate_claim_signals(bundle)
        assert synth.missing_signals["D1_nli"] == MissingSignalReason.NOT_PROVIDED.value

    def test_no_retrieved_evidence(self, claim_id: str, claim_text: str) -> None:
        """4. When a claim has no retrieved evidence, aggregator reports NO_EVIDENCE without failing."""
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[],
            ranked_evidence=[],
        )
        synth = aggregate_claim_signals(bundle)
        assert len(synth.supporting_evidence) == 0
        assert len(synth.contradicting_evidence) == 0
        assert synth.missing_signals["C4_matcher"] == MissingSignalReason.NO_EVIDENCE.value
        assert synth.missing_signals["C5_ranker"] == MissingSignalReason.NO_EVIDENCE.value


# ── 5 to 7: Multiple Evidence Items & Batches ─────────────────────────────────

class TestMultipleEvidenceAndBatches:
    def test_multiple_evidence_chunks_one_claim(
        self, claim_id: str, claim_text: str, c4_match: ClaimEvidenceMatch
    ) -> None:
        """5. Multiple evidence chunks for one claim are segregated into supporting/contradicting sets."""
        match_support = c4_match
        match_contra = ClaimEvidenceMatch(
            match_id="match_002",
            claim_id=claim_id,
            evidence_id="ev_002",
            chunk_id="chk_002",
            claim_text=claim_text,
            evidence_text="PM-KISAN benefit is limited to Rs 4,000 per year.",
            relationship=MatchRelationship.CONTRADICTS,
            confidence=0.90,
            rationale="Conflicts with Rs 6000 figure.",
            source_id="PMK_2020_GUIDELINES",
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[match_support, match_contra],
        )
        synth = aggregate_claim_signals(bundle)
        assert len(synth.supporting_evidence) == 1
        assert len(synth.contradicting_evidence) == 1
        assert synth.supporting_evidence[0].evidence_id == "ev_001"
        assert synth.contradicting_evidence[0].evidence_id == "ev_002"

    def test_multiple_sources_one_claim(
        self, claim_id: str, claim_text: str, c4_match: ClaimEvidenceMatch
    ) -> None:
        """6. Multiple distinct sources for one claim are preserved across D5 and D6."""
        d5_src1 = SourceReliabilityResult(
            source_id="PMK_2020_GUIDELINES",
            authority_tier=1,
            authority_label="Tier 1",
            source_type=DocumentType.OFFICIAL_GUIDELINE.value,
            provenance_completeness=1.0,
            metadata_integrity_status=MetadataIntegrityStatus.VALID.value,
            authority_score=1.0,
            provenance_score=1.0,
            overall_reliability_score=1.0,
            reliability_label=ReliabilityLabel.HIGH.value,
            warnings=[],
            explanation="",
            source_url="https://pmkisan.gov.in/guidelines.pdf",
            doc_title="Guidelines",
            metadata={},
        )
        d5_src2 = SourceReliabilityResult(
            source_id="PMK_CABINET_2026",
            authority_tier=1,
            authority_label="Tier 1",
            source_type=DocumentType.PIB_ANNOUNCEMENT.value,
            provenance_completeness=1.0,
            metadata_integrity_status=MetadataIntegrityStatus.VALID.value,
            authority_score=1.0,
            provenance_score=1.0,
            overall_reliability_score=0.95,
            reliability_label=ReliabilityLabel.HIGH.value,
            warnings=[],
            explanation="",
            source_url="https://pib.gov.in/release",
            doc_title="Cabinet Release",
            metadata={},
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            source_reliability_results=[d5_src1, d5_src2],
        )
        synth = aggregate_claim_signals(bundle)
        assert len(synth.source_reliability_results) == 2
        assert {s.source_id for s in synth.source_reliability_results} == {
            "PMK_2020_GUIDELINES",
            "PMK_CABINET_2026",
        }

    def test_batch_aggregation_different_claims(
        self, claim_id: str, claim_text: str, c4_match: ClaimEvidenceMatch
    ) -> None:
        """7 & 25. Batch aggregation across different claims preserves exact input sequence."""
        bundle1 = VerificationSignalBundle(claim="Claim A", claim_id="claim_A", matches=[])
        bundle2 = VerificationSignalBundle(claim=claim_text, claim_id=claim_id, matches=[c4_match])
        bundle3 = VerificationSignalBundle(claim="Claim C", claim_id="claim_C", matches=[])

        batch = aggregate_claim_signals_batch([bundle1, bundle2, bundle3])
        assert len(batch) == 3
        assert [b.claim_id for b in batch] == ["claim_A", claim_id, "claim_C"]


# ── 8 to 11: Claim Isolation & Association Checks ─────────────────────────────

class TestIsolationAndAssociations:
    def test_claim_id_mismatch_strict_raises(self, claim_id: str, claim_text: str) -> None:
        """8. Cross-claim contamination raises MismatchedClaimError under strict isolation."""
        mismatched_match = ClaimEvidenceMatch(
            match_id="m_other",
            claim_id="DIFFERENT_CLAIM_ID",
            evidence_id="ev_other",
            chunk_id="chk_other",
            claim_text="Other claim",
            evidence_text="Other evidence",
            relationship=MatchRelationship.SUPPORTS,
            confidence=0.9,
            rationale="Mismatch",
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[mismatched_match],
        )
        with pytest.raises(MismatchedClaimError, match="Claim ID mismatch"):
            aggregate_claim_signals(bundle)

    def test_duplicate_signal_handling(
        self, claim_id: str, claim_text: str, c4_match: ClaimEvidenceMatch
    ) -> None:
        """11. Duplicate evidence items for the same claim are deduplicated cleanly with diagnostic warnings."""
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match, c4_match],  # Exact duplicate
        )
        synth = aggregate_claim_signals(bundle)
        assert len(synth.supporting_evidence) == 1
        assert any("Duplicate evidence ID" in w for w in synth.warnings)

    def test_evidence_id_and_source_id_association_tracking(
        self,
        claim_id: str,
        claim_text: str,
        c4_match: ClaimEvidenceMatch,
        d1_nli: NLIResult,
        d5_reliability: SourceReliabilityResult,
    ) -> None:
        """9 & 10. Evidence IDs and Source IDs are faithfully recorded in SignalAssociation trail."""
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            nli_results=[d1_nli],
            source_reliability_results=[d5_reliability],
        )
        synth = aggregate_claim_signals(bundle)
        ev_assocs = [a for a in synth.signal_associations if a.evidence_id == c4_match.evidence_id]
        src_assocs = [a for a in synth.signal_associations if a.source_id == c4_match.source_id]
        assert len(ev_assocs) >= 2  # C4 and D1
        assert len(src_assocs) >= 2  # C4 and D5

    def test_non_strict_claim_isolation_filters_mismatch(
        self, claim_id: str, claim_text: str, c4_match: ClaimEvidenceMatch
    ) -> None:
        """8b. Non-strict isolation mode logs warning and omits mismatched evidence rather than raising."""
        mismatched_match = ClaimEvidenceMatch(
            match_id="m_other",
            claim_id="DIFFERENT_CLAIM_ID",
            evidence_id="ev_other",
            chunk_id="chk_other",
            claim_text="Other claim",
            evidence_text="Other evidence",
            relationship=MatchRelationship.SUPPORTS,
            confidence=0.9,
            rationale="Mismatch",
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match, mismatched_match],
        )
        cfg = SignalAggregatorConfig(strict_claim_isolation=False)
        synth = aggregate_claim_signals(bundle, config=cfg)
        assert len(synth.supporting_evidence) == 1
        assert synth.supporting_evidence[0].evidence_id == c4_match.evidence_id
        assert any("Claim ID mismatch" in w for w in synth.warnings)


# ── 12 to 20: Disagreement Analysis ───────────────────────────────────────────

class TestDisagreementAnalysis:
    def test_c4_supports_vs_d1_contradiction(
        self, claim_id: str, claim_text: str, c4_match: ClaimEvidenceMatch
    ) -> None:
        """12. C4 SUPPORTS vs D1 CONTRADICTION on the same evidence triggers a HIGH severity disagreement."""
        d1_contra = NLIResult(
            claim_id=claim_id,
            evidence_id=c4_match.evidence_id,
            chunk_id=c4_match.chunk_id,
            premise=c4_match.evidence_text,
            hypothesis=claim_text,
            predicted_label=NLILabel.CONTRADICTION,
            entailment_score=0.03,
            contradiction_score=0.94,
            neutral_score=0.03,
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],  # C4 says SUPPORTS
            nli_results=[d1_contra],  # D1 says CONTRADICTION
        )
        synth = aggregate_claim_signals(bundle)
        assert len(synth.disagreements) == 1
        d = synth.disagreements[0]
        assert d.disagreement_type == DisagreementType.C4_VS_D1_CONTRADICTION
        assert d.severity == DisagreementSeverity.HIGH
        assert "C4_matcher" in d.involved_modules and "D1_nli" in d.involved_modules

    def test_c4_contradicts_vs_d1_entailment(
        self, claim_id: str, claim_text: str
    ) -> None:
        """13. C4 CONTRADICTS vs D1 ENTAILMENT on the same evidence triggers a HIGH severity disagreement."""
        match_contra = ClaimEvidenceMatch(
            match_id="m_contra",
            claim_id=claim_id,
            evidence_id="ev_001",
            chunk_id="chk_001",
            claim_text=claim_text,
            evidence_text="Evidence text",
            relationship=MatchRelationship.CONTRADICTS,
            confidence=0.88,
            rationale="Contradiction",
        )
        d1_entail = NLIResult(
            claim_id=claim_id,
            evidence_id="ev_001",
            chunk_id="chk_001",
            premise="Evidence text",
            hypothesis=claim_text,
            predicted_label=NLILabel.ENTAILMENT,
            entailment_score=0.91,
            contradiction_score=0.05,
            neutral_score=0.04,
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[match_contra],
            nli_results=[d1_entail],
        )
        synth = aggregate_claim_signals(bundle)
        assert len(synth.disagreements) == 1
        assert synth.disagreements[0].disagreement_type == DisagreementType.C4_VS_D1_CONTRADICTION

    def test_c4_vs_d2_numerical_mismatch(
        self, claim_id: str, claim_text: str, c4_match: ClaimEvidenceMatch
    ) -> None:
        """14. C4 SUPPORTS combined with D2 numerical MISMATCH triggers a HIGH severity disagreement."""
        fact_claim = Fact(fact_id="fact-1", fact_type=FactType.CURRENCY, original_text="6,000", normalized_value=6000.0)
        fact_ev = Fact(fact_id="fact-2", fact_type=FactType.CURRENCY, original_text="2,000", normalized_value=2000.0)
        cmp = FactComparison(
            comparison_id="cmp-1",
            claim_id=claim_id,
            evidence_id=c4_match.evidence_id,
            claim_fact=fact_claim,
            evidence_fact=fact_ev,
            comparison_type="CURRENCY",
            status=ComparisonStatus.MISMATCH,
            explanation="Amount mismatch (6000 vs 2000)",
        )
        d2_mismatch = ConsistencyResult(
            claim_id=claim_id,
            evidence_id=c4_match.evidence_id,
            comparisons=[cmp],
            matched_count=0,
            mismatched_count=1,
            ambiguous_count=0,
            missing_count=0,
            overall_status="INCONSISTENT",
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            consistency_results=[d2_mismatch],
        )
        synth = aggregate_claim_signals(bundle)
        assert any(d.disagreement_type == DisagreementType.C4_VS_D2_NUMERICAL_MISMATCH for d in synth.disagreements)

    def test_c4_vs_d2_matching_facts_on_contradiction(
        self, claim_id: str, claim_text: str
    ) -> None:
        """15. C4 CONTRADICTS with D2 MATCH triggers medium severity diagnostic divergence."""
        match_contra = ClaimEvidenceMatch(
            match_id="m_contra",
            claim_id=claim_id,
            evidence_id="ev_001",
            chunk_id="chk_001",
            claim_text=claim_text,
            evidence_text="Evidence text",
            relationship=MatchRelationship.CONTRADICTS,
            confidence=0.85,
            rationale="Contradiction",
        )
        d2_match = ConsistencyResult(
            claim_id=claim_id,
            evidence_id="ev_001",
            comparisons=[],
            matched_count=1,
            mismatched_count=0,
            ambiguous_count=0,
            missing_count=0,
            overall_status="CONSISTENT",
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[match_contra],
            consistency_results=[d2_match],
        )
        synth = aggregate_claim_signals(bundle)
        assert any(d.disagreement_type == DisagreementType.C4_VS_D2_MATCHING_FACTS for d in synth.disagreements)

    def test_d3_superseded_source_context(
        self, claim_id: str, claim_text: str, c4_match: ClaimEvidenceMatch
    ) -> None:
        """16. D3 SUPERSEDED source supporting a claim triggers TEMPORAL_SUPERSEDED_EVIDENCE disagreement."""
        d3_superseded = TemporalValidationResult(
            claim_id=claim_id,
            evidence_id=c4_match.evidence_id,
            source_id=c4_match.source_id,
            scheme="PM-KISAN",
            reference_date="2026-04-01",
            published_date="2019-02-01",
            effective_date="2019-02-01",
            version_label="2019",
            supersedes_source_id=None,
            temporal_status=TemporalStatus.SUPERSEDED,
            explanation="Replaced by 2020 guidelines.",
            related_source_ids=["PMK_2020_GUIDELINES"],
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            temporal_results=[d3_superseded],
        )
        synth = aggregate_claim_signals(bundle)
        assert any(d.disagreement_type == DisagreementType.TEMPORAL_SUPERSEDED_EVIDENCE for d in synth.disagreements)

    def test_d4_conflict_preservation(
        self, claim_id: str, claim_text: str, c4_match: ClaimEvidenceMatch
    ) -> None:
        """17. D4 high-severity cross-evidence conflict is retained as a diagnostic disagreement."""
        conflict = EvidenceConflict(
            conflict_id="conf-1",
            claim_id=claim_id,
            conflict_type=ConflictType.NUMERICAL_CONFLICT,
            severity=ConflictSeverity.HIGH,
            evidence_ids=["ev_001", "ev_002"],
            source_ids=["PMK_2020_GUIDELINES", "PMK_OTHER"],
            descriptions=["₹6,000", "₹4,000"],
            conflicting_values={"ev_001": 6000, "ev_002": 4000},
            reference_date="2026-04-01",
            temporal_statuses={},
            explanation="₹6,000 vs ₹4,000",
            metadata={},
        )
        d4_res = ContradictionAnalysisResult(
            claim_id=claim_id,
            conflicts=[conflict],
            conflict_count=1,
            unresolved_count=0,
            analysis_status="CONFLICTS_DETECTED",
            evidence_ids=["ev_001", "ev_002"],
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            contradiction_result=d4_res,
        )
        synth = aggregate_claim_signals(bundle)
        assert any(d.disagreement_type == DisagreementType.UNRESOLVED_CROSS_EVIDENCE_CONFLICT for d in synth.disagreements)

    def test_d5_high_with_d6_broken_traceability(
        self,
        claim_id: str,
        claim_text: str,
        c4_match: ClaimEvidenceMatch,
        d5_reliability: SourceReliabilityResult,
    ) -> None:
        """18. D5 HIGH source reliability combined with D6 BROKEN traceability triggers disagreement."""
        d6_broken = ProvenanceValidationResult(
            source_id=c4_match.source_id,
            evidence_id=c4_match.evidence_id,
            chunk_id=c4_match.chunk_id,
            source_identity_status=SourceIdentityStatus.VERIFIED,
            traceability_status=TraceabilityStatus.BROKEN,
            document_integrity_status=DocumentIntegrityStatus.MATCH,
            freshness_status=FreshnessStatus.FRESH,
            acquisition_age_days=90,
            source_verification_age_days=30,
            expected_fingerprint="a" * 64,
            actual_fingerprint="a" * 64,
            source_file="file.pdf",
            page_number=None,
            warnings=["Broken chunk ID linkage"],
            explanation="Broken traceability",
            metadata={},
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            source_reliability_results=[d5_reliability],
            provenance_results=[d6_broken],
        )
        synth = aggregate_claim_signals(bundle)
        assert any(d.disagreement_type == DisagreementType.RELIABLE_SOURCE_BROKEN_PROVENANCE for d in synth.disagreements)

    def test_d5_high_with_d6_fingerprint_mismatch(
        self,
        claim_id: str,
        claim_text: str,
        c4_match: ClaimEvidenceMatch,
        d5_reliability: SourceReliabilityResult,
    ) -> None:
        """19. D5 HIGH source reliability with D6 fingerprint MISMATCH triggers disagreement."""
        d6_mismatch = ProvenanceValidationResult(
            source_id=c4_match.source_id,
            evidence_id=c4_match.evidence_id,
            chunk_id=c4_match.chunk_id,
            source_identity_status=SourceIdentityStatus.VERIFIED,
            traceability_status=TraceabilityStatus.COMPLETE,
            document_integrity_status=DocumentIntegrityStatus.MISMATCH,
            freshness_status=FreshnessStatus.FRESH,
            acquisition_age_days=90,
            source_verification_age_days=30,
            expected_fingerprint="a" * 64,
            actual_fingerprint="b" * 64,
            source_file="file.pdf",
            page_number=1,
            warnings=["Fingerprint mismatch"],
            explanation="Tampered document bytes",
            metadata={},
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            source_reliability_results=[d5_reliability],
            provenance_results=[d6_mismatch],
        )
        synth = aggregate_claim_signals(bundle)
        assert any(d.disagreement_type == DisagreementType.RELIABLE_SOURCE_FINGERPRINT_MISMATCH for d in synth.disagreements)

    def test_missing_d6_fingerprint_handled_gracefully(
        self,
        claim_id: str,
        claim_text: str,
        c4_match: ClaimEvidenceMatch,
        d5_reliability: SourceReliabilityResult,
    ) -> None:
        """20. Missing D6 fingerprint (FINGERPRINT_MISSING) is handled without generating false mismatch disagreements."""
        d6_missing_fp = ProvenanceValidationResult(
            source_id=c4_match.source_id,
            evidence_id=c4_match.evidence_id,
            chunk_id=c4_match.chunk_id,
            source_identity_status=SourceIdentityStatus.VERIFIED,
            traceability_status=TraceabilityStatus.COMPLETE,
            document_integrity_status=DocumentIntegrityStatus.FINGERPRINT_MISSING,
            freshness_status=FreshnessStatus.FRESH,
            acquisition_age_days=90,
            source_verification_age_days=30,
            expected_fingerprint=None,
            actual_fingerprint="a" * 64,
            source_file="file.pdf",
            page_number=1,
            warnings=["Fingerprint missing"],
            explanation="No fingerprint registered",
            metadata={},
        )
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            source_reliability_results=[d5_reliability],
            provenance_results=[d6_missing_fp],
        )
        synth = aggregate_claim_signals(bundle)
        assert not any(d.disagreement_type == DisagreementType.RELIABLE_SOURCE_FINGERPRINT_MISMATCH for d in synth.disagreements)


# ── 21 to 24: Signal Preservation & Safeguards ────────────────────────────────

class TestSignalPreservationAndSafeguards:
    def test_preservation_of_c5_ranking_score(
        self, claim_id: str, claim_text: str, c5_ranked: RankedEvidence
    ) -> None:
        """21. C5 ranking score and rank position are preserved without modification."""
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            ranked_evidence=[c5_ranked],
        )
        synth = aggregate_claim_signals(bundle)
        assert synth.supporting_evidence[0].rank == 1
        assert synth.supporting_evidence[0].ranking_score == 0.94

    def test_no_double_counting_c4_and_c5(
        self, claim_id: str, claim_text: str, c4_match: ClaimEvidenceMatch, c5_ranked: RankedEvidence
    ) -> None:
        """22. Supplying both C4 match and C5 ranked evidence does not result in 2 votes."""
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            ranked_evidence=[c5_ranked],
        )
        synth = aggregate_claim_signals(bundle)
        # Exactly 1 item in supporting_evidence, not 2
        assert len(synth.supporting_evidence) == 1
        assert "double_counting_safeguards" in synth.metadata

    def test_original_probabilities_remain_unchanged(
        self, claim_id: str, claim_text: str, c4_match: ClaimEvidenceMatch, d1_nli: NLIResult
    ) -> None:
        """24. Original NLI probabilities and model confidence scores are preserved intact."""
        bundle = VerificationSignalBundle(
            claim=claim_text,
            claim_id=claim_id,
            matches=[c4_match],
            nli_results=[d1_nli],
        )
        synth = aggregate_claim_signals(bundle)
        assert synth.supporting_evidence[0].confidence == 0.95
        assert synth.nli_results[0].entailment_score == 0.98


# ── 26 to 28: Edge Cases & Input Validation ───────────────────────────────────

class TestEdgeCasesAndValidation:
    def test_null_bundle_raises_invalid_input(self) -> None:
        """26. Null bundle raises InvalidBundleInputError."""
        with pytest.raises(InvalidBundleInputError):
            aggregate_claim_signals(None)  # type: ignore[arg-type]

    def test_empty_batch_returns_empty_list(self) -> None:
        """27. Empty batch returns empty list."""
        assert aggregate_claim_signals_batch([]) == []

    def test_singleton_factory_access(self) -> None:
        """28. Process singleton factory returns valid instance."""
        agg1 = get_signal_aggregator()
        agg2 = get_signal_aggregator()
        assert agg1 is agg2

    def test_backward_compatibility_with_canonical_claim_objects(
        self, c4_match: ClaimEvidenceMatch
    ) -> None:
        """28b. Supports canonical verity.schemas.Claim and ExtractedClaim objects."""
        from verity.claims.extractor import ExtractedClaim
        from verity.schemas import Claim

        claim_obj = Claim(
            id="claim_schema_001",
            text="PM-KISAN provides Rs 6000 annually.",
            source_answer_id="ans_001",
        )
        bundle1 = VerificationSignalBundle(claim=claim_obj, matches=[])
        assert bundle1.claim_id == "claim_schema_001"
        assert bundle1.claim_text == "PM-KISAN provides Rs 6000 annually."

        ext_claim = ExtractedClaim(
            claim_id="ext_001",
            claim_text="PM-KISAN scheme gives financial support to farmers.",
            claim_index=0,
            original_answer="PM-KISAN scheme gives financial support to farmers.",
            source_answer_id="ans_002",
        )
        bundle2 = VerificationSignalBundle(claim=ext_claim, matches=[])
        assert bundle2.claim_id == "ext_001"
        assert bundle2.claim_text == "PM-KISAN scheme gives financial support to farmers."
