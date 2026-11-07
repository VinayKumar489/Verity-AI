"""
tests/test_verification_service.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive unit and orchestration tests for VerificationService (Phase 2 & 7).
Covers C1–C5 and D1–D7 coordination, claim isolation, missing evidence handling,
and provenance preservation.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from verity.claims.classifier import ClaimCategory, ClaimClassification
from verity.claims.extractor import ExtractedClaim
from verity.claims.matcher import ClaimEvidenceMatch, MatchRelationship
from verity.retrieval.ranker import RankedEvidence, RankedEvidenceSet
from verity.retrieval.retriever import EvidenceResult
from verity.retrieval.vector_store import VectorStore
from verity.services.verification_service import (
    ClaimExtractionFailureError,
    InvalidVerificationRequestError,
    VerificationService,
)
from verity.verification.consistency import ComparisonStatus, ConsistencyResult
from verity.verification.contradiction import ContradictionAnalysisResult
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
    DisagreementSeverity,
    DisagreementType,
    SignalDisagreement,
)
from verity.verification.source_reliability import (
    AuthorityTier,
    DocumentType,
    MetadataIntegrityStatus,
    ReliabilityLabel,
    SourceReliabilityResult,
)
from verity.verification.temporal import TemporalStatus, TemporalValidationResult


# ── Synthetic Helpers ─────────────────────────────────────────────────────────

def make_extracted_claim(claim_id: str, text: str, index: int = 0) -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=claim_id,
        claim_text=text,
        claim_index=index,
        original_answer=text,
        source_answer_id="ans-test-01",
    )


def make_evidence_result(
    claim_id: str,
    evidence_id: str,
    text: str = "Evidence text",
    source_id: str = "src_pmkisan",
) -> EvidenceResult:
    return EvidenceResult(
        evidence_id=evidence_id,
        claim_id=claim_id,
        chunk_id=f"chunk-{evidence_id}",
        evidence_text=text,
        similarity_score=0.88,
        source_id=source_id,
        scheme="PM-KISAN",
        doc_title="PM-KISAN Operational Guidelines",
        source_url="https://pmkisan.gov.in/guidelines.pdf",
        published_date="2020-01-01",
        effective_date="2019-12-01",
        version_label="v2.0",
        authority_tier=1,
        start_page=3,
        end_page=4,
        source_file="data/raw/pmkisan_guidelines.pdf",
    )


def make_match(
    claim_id: str,
    evidence_id: str,
    relationship: MatchRelationship = MatchRelationship.SUPPORTS,
) -> ClaimEvidenceMatch:
    return ClaimEvidenceMatch(
        match_id=f"match-{claim_id}-{evidence_id}",
        claim_id=claim_id,
        evidence_id=evidence_id,
        chunk_id=f"chunk-{evidence_id}",
        claim_text="Claim text",
        evidence_text="Evidence text",
        relationship=relationship,
        confidence=0.95,
        rationale="Clear agreement.",
        source_id="src_pmkisan",
        scheme="PM-KISAN",
        doc_title="PM-KISAN Operational Guidelines",
        source_url="https://pmkisan.gov.in/guidelines.pdf",
        published_date="2020-01-01",
        effective_date="2019-12-01",
        version_label="v2.0",
        authority_tier=1,
        start_page=3,
        end_page=4,
    )


def make_ranked_set(
    claim_id: str,
    evidence_id: str,
    relationship: MatchRelationship = MatchRelationship.SUPPORTS,
) -> RankedEvidenceSet:
    ranked_ev = RankedEvidence(
        claim_id=claim_id,
        evidence_id=evidence_id,
        chunk_id=f"chunk-{evidence_id}",
        rank=1,
        ranking_score=0.92,
        relationship=relationship,
        similarity_score=0.88,
        confidence=0.95,
        ranking_reasons=["High relationship support", "High dense similarity"],
        source_id="src_pmkisan",
        scheme="PM-KISAN",
        doc_title="PM-KISAN Operational Guidelines",
        source_url="https://pmkisan.gov.in/guidelines.pdf",
        published_date="2020-01-01",
        effective_date="2019-12-01",
        version_label="v2.0",
        authority_tier=1,
        start_page=3,
        end_page=4,
        source_file="data/raw/pmkisan_guidelines.pdf",
        evidence_text="The PM-KISAN scheme provides Rs 6,000 per year.",
    )
    return RankedEvidenceSet(
        claim_id=claim_id,
        ranked_evidence=[ranked_ev],
        supporting=[ranked_ev] if relationship == MatchRelationship.SUPPORTS else [],
        contradicting=[ranked_ev] if relationship == MatchRelationship.CONTRADICTS else [],
        other=[] if relationship in (MatchRelationship.SUPPORTS, MatchRelationship.CONTRADICTS) else [ranked_ev],
    )


# ── Test Suite ────────────────────────────────────────────────────────────────

class TestVerificationServiceValidation:
    def test_invalid_short_answer_raises(self):
        service = VerificationService()
        with pytest.raises(InvalidVerificationRequestError, match="at least 5 characters"):
            service.verify_answer("   ")

        with pytest.raises(InvalidVerificationRequestError, match="at least 5 characters"):
            service.verify_answer("abc")

    def test_zero_claims_extracted_returns_clean_response(self):
        mock_extractor = MagicMock()
        mock_extractor.compute_answer_id.return_value = "ans-test-0"
        mock_extractor.extract.return_value = []

        service = VerificationService(claim_extractor=mock_extractor)
        result = service.verify_answer("Greetings! I hope you have a wonderful day.")

        assert result.claim_count == 0
        assert result.claims == []
        assert result.status == "NO_CLAIMS_EXTRACTED"
        assert "No verifiable atomic factual claims" in result.summary

    def test_claim_extraction_failure_raises_service_error(self):
        mock_extractor = MagicMock()
        mock_extractor.compute_answer_id.return_value = "ans-test-err"
        mock_extractor.extract.side_effect = RuntimeError("Gemini API connection refused")

        service = VerificationService(claim_extractor=mock_extractor)
        with pytest.raises(ClaimExtractionFailureError, match="Claim extraction stage failed"):
            service.verify_answer("PM-KISAN provides 6000 rupees.")


@pytest.fixture
def mock_service():
    claim_id = "claim-01"
    claim_text = "PM-KISAN provides Rs 6,000 per year."
    extracted = make_extracted_claim(claim_id, claim_text, 0)

    # Mock C1 Extractor
    extractor = MagicMock()
    extractor.compute_answer_id.return_value = "ans-01"
    extractor.extract.return_value = [extracted]

    # Mock C2 Classifier
    classifier = MagicMock()
    classifier.classify_claims.return_value = [
        ClaimClassification(
            claim_id=claim_id,
            claim_text=claim_text,
            primary_category=ClaimCategory.FINANCIAL,
            confidence=0.95,
            rationale="Mentions financial amount.",
        )
    ]

    # Mock C3 Retriever
    retriever = MagicMock()
    ev_item = make_evidence_result(claim_id, "ev-01", "PM-KISAN provides Rs 6,000 annually.")
    retriever.retrieve_evidence.return_value = [ev_item]

    # Mock C4 Matcher
    matcher = MagicMock()
    match_item = make_match(claim_id, "ev-01", MatchRelationship.SUPPORTS)
    matcher.match.return_value = [match_item]

    # Mock C5 Ranker
    ranker = MagicMock()
    ranked_set = make_ranked_set(claim_id, "ev-01", MatchRelationship.SUPPORTS)
    ranker.rank_evidence.return_value = ranked_set

    # Mock D1 NLI
    nli = MagicMock()
    nli.verify_evidence.return_value = [
        NLIResult(
            claim_id=claim_id,
            evidence_id="ev-01",
            chunk_id="chunk-ev-01",
            premise="PM-KISAN provides Rs 6,000 annually.",
            hypothesis=claim_text,
            predicted_label=NLILabel.ENTAILMENT,
            entailment_score=0.98,
            contradiction_score=0.01,
            neutral_score=0.01,
            model_name="test-nli-model",
        )
    ]

    # Mock D2 Consistency
    consistency = MagicMock()
    consistency.check.return_value = ConsistencyResult(
        claim_id=claim_id,
        evidence_id="ev-01",
        comparisons=[],
        matched_count=1,
        mismatched_count=0,
        ambiguous_count=0,
        missing_count=0,
        overall_status="CONSISTENT",
    )

    # Mock D3 Temporal
    temporal = MagicMock()
    temporal.validate.return_value = TemporalValidationResult(
        claim_id=claim_id,
        evidence_id="ev-01",
        source_id="src_pmkisan",
        scheme="PM-KISAN",
        reference_date="2024-01-01",
        published_date="2020-01-01",
        effective_date="2019-12-01",
        version_label="v2.0",
        supersedes_source_id=None,
        temporal_status=TemporalStatus.VALID_AT_REFERENCE_DATE,
        explanation="Evidence is effective.",
    )

    # Mock D4 Contradiction
    contradiction = MagicMock()
    contradiction.analyze.return_value = ContradictionAnalysisResult(
        claim_id=claim_id,
        conflicts=[],
        conflict_count=0,
        unresolved_count=0,
        analysis_status="NO_CONFLICTS",
        evidence_ids=["ev-01"],
    )

    # Mock D5 Source Reliability
    reliability = MagicMock()
    reliability.assess_source.return_value = SourceReliabilityResult(
        source_id="src_pmkisan",
        authority_tier=1,
        authority_label="Tier 1 Official Ministry",
        source_type="guidelines",
        provenance_completeness=1.0,
        metadata_integrity_status="valid",
        authority_score=1.0,
        provenance_score=1.0,
        overall_reliability_score=0.95,
        reliability_label="HIGH",
        warnings=[],
        explanation="Authoritative official guidelines.",
        source_url="https://pmkisan.gov.in/guidelines.pdf",
        doc_title="PM-KISAN Operational Guidelines",
        metadata={"domain": "pmkisan.gov.in"},
    )

    # Mock D6 Provenance
    provenance = MagicMock()
    provenance.validate.return_value = ProvenanceValidationResult(
        source_id="src_pmkisan",
        evidence_id="ev-01",
        chunk_id="chunk-ev-01",
        source_identity_status=SourceIdentityStatus.VERIFIED,
        traceability_status=TraceabilityStatus.COMPLETE,
        document_integrity_status=DocumentIntegrityStatus.MATCH,
        freshness_status=FreshnessStatus.FRESH,
        acquisition_age_days=10,
        source_verification_age_days=5,
        expected_fingerprint="abc",
        actual_fingerprint="abc",
        source_file="data/raw/pmkisan_guidelines.pdf",
        page_number=3,
        warnings=[],
        explanation="Traceable to official document.",
        metadata={},
    )

    # Mock D7 Signal Aggregator
    aggregator = MagicMock()
    aggregator.aggregate.return_value = ClaimEvidenceSynthesis(
        claim_id=claim_id,
        claim_text=claim_text,
        supporting_evidence=[ranked_set.ranked_evidence[0]],
        contradicting_evidence=[],
        partially_supporting_evidence=[],
        not_relevant_evidence=[],
        insufficient_evidence=[],
        nli_results=[],
        consistency_results=[],
        temporal_results=[],
        contradiction_result=None,
        source_reliability_results=[],
        provenance_results=[],
        signal_associations=[],
        missing_signals={},
        disagreements=[],
        warnings=[],
        explanation="",
        metadata={},
    )

    return VerificationService(
        claim_extractor=extractor,
        claim_classifier=classifier,
        evidence_retriever=retriever,
        claim_matcher=matcher,
        evidence_ranker=ranker,
        nli_verifier=nli,
        consistency_checker=consistency,
        temporal_validator=temporal,
        contradiction_analyzer=contradiction,
        source_reliability_assessor=reliability,
        provenance_validator=provenance,
        signal_aggregator=aggregator,
    )


class TestVerificationServiceOrchestration:
    def test_full_pipeline_success(self, mock_service):
        response = mock_service.verify_answer(
            answer="PM-KISAN provides Rs 6,000 per year.",
            scheme="PM-KISAN",
            reference_date="2024-01-01",
        )

        assert response.claim_count == 1
        assert response.status == "COMPLETED"
        assert response.processing_time_ms > 0

        c_res = response.claims[0]
        assert c_res.claim_id == "claim-01"
        assert c_res.status == "COMPLETED"

        # Classification
        assert c_res.classification is not None
        assert c_res.classification.primary_category == "FINANCIAL"

        # Evidence & Ranking
        assert c_res.evidence_count == 1
        assert len(c_res.ranked_evidence) == 1
        assert c_res.ranked_evidence[0].evidence_id == "ev-01"
        assert c_res.ranked_evidence[0].relationship == "SUPPORTS"

        # D1 NLI
        assert len(c_res.nli_results) == 1
        assert c_res.nli_results[0].predicted_label == "ENTAILMENT"

        # D2 Consistency
        assert len(c_res.consistency_results) == 1
        assert c_res.consistency_results[0].overall_status == "CONSISTENT"

        # D3 Temporal
        assert len(c_res.temporal_results) == 1
        assert c_res.temporal_results[0].temporal_status == "VALID_AT_REFERENCE_DATE"

        # D4 Contradiction
        assert c_res.contradiction_analysis is not None
        assert c_res.contradiction_analysis.analysis_status == "NO_CONFLICTS"

        # D5 Reliability & D6 Provenance
        assert len(c_res.source_reliability) == 1
        assert c_res.source_reliability[0].authority_tier == 1
        assert len(c_res.provenance_validation) == 1
        assert c_res.provenance_validation[0].traceability_status == "complete"

        # D7 Synthesis
        assert c_res.synthesis is not None
        assert c_res.synthesis.total_evidence_count == 1
        assert c_res.synthesis.supporting_count == 1

        # Provenance trail
        assert len(c_res.provenance_trail) == 1
        assert c_res.provenance_trail[0].passage_id == "chunk-ev-01"

    def test_missing_evidence_handled_without_crashing(self):
        """When vector store returns no evidence for a claim, handle gracefully."""
        claim_id = "claim-no-ev"
        claim_text = "Unknown obscure scheme claim."
        extracted = make_extracted_claim(claim_id, claim_text, 0)

        extractor = MagicMock()
        extractor.compute_answer_id.return_value = "ans-02"
        extractor.extract.return_value = [extracted]

        classifier = MagicMock()
        classifier.classify_claims.return_value = []

        retriever = MagicMock()
        retriever.retrieve_evidence.return_value = []  # No evidence found

        aggregator = MagicMock()
        aggregator.aggregate.return_value = ClaimEvidenceSynthesis(
            claim_id=claim_id,
            claim_text=claim_text,
            supporting_evidence=[],
            contradicting_evidence=[],
            partially_supporting_evidence=[],
            not_relevant_evidence=[],
            insufficient_evidence=[],
            nli_results=[],
            consistency_results=[],
            temporal_results=[],
            contradiction_result=None,
            source_reliability_results=[],
            provenance_results=[],
            signal_associations=[],
            missing_signals={"c4_c5": "NO_EVIDENCE"},
            disagreements=[],
            warnings=["No evidence found."],
            explanation="",
            metadata={},
        )

        service = VerificationService(
            claim_extractor=extractor,
            claim_classifier=classifier,
            evidence_retriever=retriever,
            signal_aggregator=aggregator,
        )

        response = service.verify_answer(claim_text)
        assert response.claim_count == 1
        c_res = response.claims[0]
        assert c_res.status == "NO_EVIDENCE_FOUND"
        assert c_res.evidence_count == 0
        assert c_res.ranked_evidence == []
        assert c_res.synthesis.missing_signals.get("c4_c5") == "NO_EVIDENCE"

    def test_claim_level_isolation(self):
        """Failure in one claim does not abort processing of other claims."""
        c1 = make_extracted_claim("claim-fail", "Failing claim text", 0)
        c2 = make_extracted_claim("claim-ok", "Working claim text", 1)

        extractor = MagicMock()
        extractor.compute_answer_id.return_value = "ans-multi"
        extractor.extract.return_value = [c1, c2]

        classifier = MagicMock()
        classifier.classify_claims.return_value = []

        retriever = MagicMock()
        # c1 fails, c2 succeeds
        def mock_retrieve(claim, scheme=None):
            if claim.claim_id == "claim-fail":
                raise RuntimeError("Corrupted retrieval embedding vector!")
            return [make_evidence_result("claim-ok", "ev-ok")]

        retriever.retrieve_evidence.side_effect = mock_retrieve

        matcher = MagicMock()
        matcher.match.return_value = [make_match("claim-ok", "ev-ok")]

        ranker = MagicMock()
        ranker.rank_evidence.return_value = make_ranked_set("claim-ok", "ev-ok")

        aggregator = MagicMock()
        aggregator.aggregate.return_value = ClaimEvidenceSynthesis(
            claim_id="claim-ok",
            claim_text="Working claim text",
            supporting_evidence=[],
            contradicting_evidence=[],
            partially_supporting_evidence=[],
            not_relevant_evidence=[],
            insufficient_evidence=[],
            nli_results=[],
            consistency_results=[],
            temporal_results=[],
            contradiction_result=None,
            source_reliability_results=[],
            provenance_results=[],
            signal_associations=[],
            missing_signals={},
            disagreements=[],
            warnings=[],
            explanation="",
            metadata={},
        )

        nli = MagicMock()
        nli.verify_evidence.return_value = []
        consistency = MagicMock()
        consistency.check.return_value = ConsistencyResult(
            claim_id="claim-ok",
            evidence_id="ev-ok",
            comparisons=[],
            matched_count=0,
            mismatched_count=0,
            ambiguous_count=0,
            missing_count=0,
            overall_status="NO_FACTS",
        )
        temporal = MagicMock()
        temporal.validate.return_value = TemporalValidationResult(
            claim_id="claim-ok",
            evidence_id="ev-ok",
            source_id="src_pmkisan",
            scheme="PM-KISAN",
            reference_date=None,
            published_date=None,
            effective_date=None,
            version_label=None,
            supersedes_source_id=None,
            temporal_status=TemporalStatus.TEMPORAL_UNDETERMINED,
            explanation="Undetermined",
        )
        contradiction = MagicMock()
        contradiction.analyze.return_value = None
        reliability = MagicMock()
        reliability.assess_source.return_value = SourceReliabilityResult(
            source_id="src_pmkisan",
            authority_tier=1,
            authority_label="Tier 1",
            source_type="guidelines",
            provenance_completeness=1.0,
            metadata_integrity_status="valid",
            authority_score=1.0,
            provenance_score=1.0,
            overall_reliability_score=1.0,
            reliability_label="HIGH",
            warnings=[],
            explanation="",
            source_url=None,
            doc_title=None,
            metadata={},
        )
        provenance = MagicMock()
        provenance.validate.return_value = ProvenanceValidationResult(
            source_id="src_pmkisan",
            evidence_id="ev-ok",
            chunk_id="chunk-ev-ok",
            source_identity_status=SourceIdentityStatus.VERIFIED,
            traceability_status=TraceabilityStatus.COMPLETE,
            document_integrity_status=DocumentIntegrityStatus.MATCH,
            freshness_status=FreshnessStatus.FRESH,
            acquisition_age_days=None,
            source_verification_age_days=None,
            expected_fingerprint=None,
            actual_fingerprint=None,
            source_file=None,
            page_number=None,
            warnings=[],
            explanation="",
            metadata={},
        )

        service = VerificationService(
            claim_extractor=extractor,
            claim_classifier=classifier,
            evidence_retriever=retriever,
            claim_matcher=matcher,
            evidence_ranker=ranker,
            nli_verifier=nli,
            consistency_checker=consistency,
            temporal_validator=temporal,
            contradiction_analyzer=contradiction,
            source_reliability_assessor=reliability,
            provenance_validator=provenance,
            signal_aggregator=aggregator,
        )

        response = service.verify_answer("Compound answer text here.")
        assert response.claim_count == 2
        # Claim 1 failed with isolated status
        assert response.claims[0].status == "STAGE_FAILED"
        assert "Corrupted retrieval embedding" in response.claims[0].error_message
        # Claim 2 succeeded
        assert response.claims[1].status == "COMPLETED"
        assert response.claims[1].evidence_count == 1

    def test_stage_failure_soft_recovery(self, mock_service):
        """When optional stage like NLI throws an error, service continues gracefully."""
        mock_service._nli_verifier.verify_evidence.side_effect = RuntimeError("GPU Out of memory")
        response = mock_service.verify_answer("PM-KISAN provides Rs 6,000 per year.")
        assert response.claim_count == 1
        c_res = response.claims[0]
        # Status is still completed because soft recovery happened
        assert c_res.status == "COMPLETED"
        assert c_res.nli_results == []

    def test_disagreements_preserved_in_synthesis_summary(self, mock_service):
        """D7 disagreements are surfaced in the final synthesis summary."""
        mock_service._signal_aggregator.aggregate.return_value = ClaimEvidenceSynthesis(
            claim_id="claim-01",
            claim_text="PM-KISAN provides Rs 6,000 per year.",
            supporting_evidence=[],
            contradicting_evidence=["ev-01"],
            partially_supporting_evidence=[],
            not_relevant_evidence=[],
            insufficient_evidence=[],
            nli_results=[],
            consistency_results=[],
            temporal_results=[],
            contradiction_result=None,
            source_reliability_results=[],
            provenance_results=[],
            signal_associations=[],
            missing_signals={},
            disagreements=[
                SignalDisagreement(
                    disagreement_type=DisagreementType.C4_VS_D1_CONTRADICTION,
                    severity=DisagreementSeverity.HIGH,
                    involved_modules=["C4_matcher", "D1_nli"],
                    evidence_id="ev-01",
                    source_id="src_pmkisan",
                    original_signals={"c4": "SUPPORTS", "d1": "CONTRADICTION"},
                    explanation="C4 found support but D1 NLI predicted contradiction.",
                )
            ],
            warnings=[],
            explanation="",
            metadata={},
        )

        response = mock_service.verify_answer("PM-KISAN provides Rs 6,000 per year.")
        synthesis = response.claims[0].synthesis
        assert synthesis.disagreements_count == 1
        assert synthesis.disagreements[0]["disagreement_type"] == "c4_vs_d1_contradiction"
        assert synthesis.disagreements[0]["severity"] == "high"


class TestVerificationServiceResearchIntegrityAndIntegration:
    def test_no_fabricated_verdicts(self, mock_service):
        """Service produces explainable syntheses, never unilateral TRUE/FALSE verdicts."""
        response = mock_service.verify_answer("PM-KISAN provides Rs 6,000 per year.")
        for claim in response.claims:
            # Check claim level
            assert not hasattr(claim, "verdict")
            assert not hasattr(claim, "truth_score")
            # Synthesis has no final single truth verdict
            assert hasattr(claim.synthesis, "supporting_count")
            assert hasattr(claim.synthesis, "contradicting_count")

    def test_multiple_claims_in_order(self):
        c1 = make_extracted_claim("claim-1", "PM-KISAN provides ₹6,000.", 0)
        c2 = make_extracted_claim("claim-2", "Payment in 3 installments.", 1)
        c3 = make_extracted_claim("claim-3", "Aadhaar is mandatory.", 2)

        extractor = MagicMock()
        extractor.compute_answer_id.return_value = "ans-3"
        extractor.extract.return_value = [c1, c2, c3]

        classifier = MagicMock()
        classifier.classify_claims.return_value = []

        retriever = MagicMock()
        retriever.retrieve_evidence.return_value = []

        service = VerificationService(
            claim_extractor=extractor,
            claim_classifier=classifier,
            evidence_retriever=retriever,
        )

        response = service.verify_answer("Three-part PM-KISAN answer text.")
        assert response.claim_count == 3
        assert [c.claim_id for c in response.claims] == ["claim-1", "claim-2", "claim-3"]
        assert [c.claim_index for c in response.claims] == [0, 1, 2]

    def test_empty_vector_store_records_limitation(self):
        """When local vector store has 0 chunks, limitation is explicitly noted."""
        vstore = VectorStore(dimension=384)
        assert vstore.size == 0

        extractor = MagicMock()
        extractor.compute_answer_id.return_value = "ans-empty-store"
        extractor.extract.return_value = [make_extracted_claim("c-empty", "Some claim text", 0)]

        classifier = MagicMock()
        classifier.classify_claims.return_value = []

        service = VerificationService(
            vector_store=vstore,
            embedder=MagicMock(),
            claim_extractor=extractor,
            claim_classifier=classifier,
        )

        response = service.verify_answer("Answer text here for testing empty store.")
        assert any("0 indexed chunks" in lim for lim in response.limitations)
        assert response.claims[0].status == "NO_EVIDENCE_FOUND"

    def test_provenance_trail_preservation(self, mock_service):
        """Provenance trail accurately preserves page numbers, passage IDs, and source titles."""
        response = mock_service.verify_answer("PM-KISAN provides Rs 6,000 per year.")
        trail = response.claims[0].provenance_trail
        assert len(trail) == 1
        rec = trail[0]
        assert rec.claim_id == "claim-01"
        assert rec.evidence_id == "ev-01"
        assert rec.passage_id == "chunk-ev-01"
        assert rec.page == 3
        assert "guidelines" in rec.document.lower() or "pm-kisan" in rec.document.lower()
        assert rec.exact_quote == "The PM-KISAN scheme provides Rs 6,000 per year."

