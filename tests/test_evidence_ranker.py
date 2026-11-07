"""
tests/test_evidence_ranker.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive test suite for C5 – Evidence Ranking Module.

Tests deterministic scoring, contradiction visibility, detail contributions,
provenance preservation, tie-breaking, and batch isolation without any external API calls.

Coverage:
1.  Direct supporting evidence ranking
2.  Contradictory evidence visibility (retained at top alongside supporting)
3.  Partial support ranking
4.  Insufficient evidence ranking
5.  Irrelevant evidence handling (low utility)
6.  Similarity score contribution
7.  Matched detail contribution
8.  Conflicting detail contribution
9.  Missing detail penalty
10. Deterministic ranking across repeated executions
11. Ranking score boundaries strictly within [0.0, 1.0]
12. Deterministic tie-breaking by evidence_id
13. Provenance preservation (source_id, url, dates, page numbers)
14. Missing optional metadata handling (None values)
15. Duplicate evidence ID handling (DuplicateEvidenceError)
16. Mismatched claim ID handling (MismatchedClaimError)
17. Empty input handling (returns empty RankedEvidenceSet)
18. Batch claim isolation (no cross-claim result mixing)
19. Batch input order preservation
20. Ranking explanation string accuracy
21. Invalid config handling (weights != 1.0)
22. Package exports from verity.retrieval
23. Regression checks for B1-B6 and C1-C4 APIs
"""
from __future__ import annotations

from typing import Any
import pytest

from verity.claims.matcher import ClaimEvidenceMatch, MatchRelationship
from verity.retrieval import (
    DuplicateEvidenceError,
    EvidenceRanker,
    EvidenceRankerConfig,
    InvalidRankerConfigError,
    InvalidRankingScoreError,
    MismatchedClaimError,
    RankedEvidence,
    RankedEvidenceSet,
    get_evidence_ranker,
    rank_evidence,
    rank_evidence_batch,
)


# ── Synthetic Helpers ─────────────────────────────────────────────────────────

def _make_match(
    evidence_id: str,
    claim_id: str = "claim-1",
    relationship: MatchRelationship = MatchRelationship.SUPPORTS,
    similarity_score: float = 0.90,
    confidence: float = 0.95,
    matched_details: list[str] | None = None,
    conflicting_details: list[str] | None = None,
    missing_details: list[str] | None = None,
    scheme: str | None = "PM-KISAN",
    source_id: str | None = "PMK_2020",
    published_date: str | None = "2020-02-01",
    effective_date: str | None = "2020-02-01",
    version_label: str | None = "v1.0",
    authority_tier: int | None = 1,
    start_page: int | None = 1,
    end_page: int | None = 2,
    metadata: dict[str, Any] | None = None,
) -> ClaimEvidenceMatch:
    return ClaimEvidenceMatch(
        match_id=f"match-{claim_id}-{evidence_id}",
        claim_id=claim_id,
        evidence_id=evidence_id,
        chunk_id=f"chunk-{evidence_id}",
        claim_text="Under PM-KISAN, farmers receive ₹6,000 per year.",
        evidence_text="Guidelines state that farmers receive financial assistance of ₹6,000 per year.",
        relationship=relationship,
        confidence=confidence,
        rationale="Match assessment rationale.",
        matched_details=matched_details or [],
        conflicting_details=conflicting_details or [],
        missing_details=missing_details or [],
        source_id=source_id,
        scheme=scheme,
        doc_title=f"Guidelines {scheme}",
        source_url="https://gov.in/doc.pdf",
        published_date=published_date,
        effective_date=effective_date,
        version_label=version_label,
        authority_tier=authority_tier,
        start_page=start_page,
        end_page=end_page,
        source_file="data/raw/doc.pdf",
        similarity_score=similarity_score,
        metadata=metadata or {"doc_type": "pdf"},
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestRelationshipAndVisibility:
    def test_direct_supporting_evidence_ranking(self):
        """Test 1: Direct supporting evidence with high confidence and similarity ranks top."""
        m_sup = _make_match("ev-sup", relationship=MatchRelationship.SUPPORTS, similarity_score=0.90, confidence=0.95)
        m_not = _make_match("ev-not", relationship=MatchRelationship.NOT_RELEVANT, similarity_score=0.50, confidence=0.90)

        result_set = rank_evidence([m_not, m_sup])
        assert len(result_set) == 2
        assert result_set[0].evidence_id == "ev-sup"
        assert result_set[0].rank == 1
        assert result_set[1].evidence_id == "ev-not"
        assert result_set[1].rank == 2

    def test_contradictory_evidence_visibility(self):
        """Test 2: Contradictory evidence is NOT buried; ranks high alongside supporting."""
        # Both SUPPORTS and CONTRADICTS have high base utility in verification
        m_sup = _make_match("ev-sup", relationship=MatchRelationship.SUPPORTS, similarity_score=0.85, confidence=0.95)
        m_con = _make_match(
            "ev-con",
            relationship=MatchRelationship.CONTRADICTS,
            similarity_score=0.88,
            confidence=0.98,
            conflicting_details=["Amount mismatch ₹10,000 vs ₹6,000"],
        )
        m_irr = _make_match("ev-irr", relationship=MatchRelationship.NOT_RELEVANT, similarity_score=0.40, confidence=0.90)

        result_set = rank_evidence([m_irr, m_sup, m_con])

        # Both m_con and m_sup should occupy the top ranks, with irrelevant far below
        top_ids = [result_set[0].evidence_id, result_set[1].evidence_id]
        assert "ev-con" in top_ids
        assert "ev-sup" in top_ids
        assert result_set[2].evidence_id == "ev-irr"

        # Check segregated groups
        assert len(result_set.supporting) == 1
        assert result_set.supporting[0].evidence_id == "ev-sup"
        assert len(result_set.contradicting) == 1
        assert result_set.contradicting[0].evidence_id == "ev-con"
        assert len(result_set.other) == 1
        assert result_set.other[0].evidence_id == "ev-irr"

    def test_partial_support_ranking(self):
        """Test 3: PARTIALLY_SUPPORTS ranks higher than INSUFFICIENT or NOT_RELEVANT."""
        m_part = _make_match("ev-part", relationship=MatchRelationship.PARTIALLY_SUPPORTS, similarity_score=0.80)
        m_insuf = _make_match("ev-insuf", relationship=MatchRelationship.INSUFFICIENT_EVIDENCE, similarity_score=0.80)
        m_not = _make_match("ev-not", relationship=MatchRelationship.NOT_RELEVANT, similarity_score=0.80)

        result_set = rank_evidence([m_not, m_insuf, m_part])
        assert [r.evidence_id for r in result_set] == ["ev-part", "ev-insuf", "ev-not"]

    def test_insufficient_evidence_ranking(self):
        """Test 4: INSUFFICIENT_EVIDENCE ranks higher than NOT_RELEVANT."""
        m_insuf = _make_match("ev-insuf", relationship=MatchRelationship.INSUFFICIENT_EVIDENCE, similarity_score=0.75)
        m_not = _make_match("ev-not", relationship=MatchRelationship.NOT_RELEVANT, similarity_score=0.75)

        result_set = rank_evidence([m_not, m_insuf])
        assert result_set[0].evidence_id == "ev-insuf"
        assert result_set[1].evidence_id == "ev-not"

    def test_irrelevant_evidence_handling(self):
        """Test 5: NOT_RELEVANT evidence receives low ranking score."""
        m_not = _make_match("ev-not", relationship=MatchRelationship.NOT_RELEVANT, similarity_score=0.30, confidence=0.90)
        result_set = rank_evidence([m_not])
        assert result_set[0].ranking_score < 0.30


class TestScoringContributions:
    def test_similarity_score_contribution(self):
        """Test 6: Between identical relationship matches, higher similarity score wins."""
        m_high_sim = _make_match("ev-high", similarity_score=0.95, confidence=0.90)
        m_low_sim = _make_match("ev-low", similarity_score=0.60, confidence=0.90)

        result_set = rank_evidence([m_low_sim, m_high_sim])
        assert result_set[0].evidence_id == "ev-high"
        assert result_set[0].ranking_score > result_set[1].ranking_score

    def test_matched_detail_contribution(self):
        """Test 7: Matched details increase the score for supporting evidence."""
        m_with_details = _make_match("ev-det", matched_details=["₹6,000", "3 installments", "farmers"])
        m_no_details = _make_match("ev-nodet", matched_details=[])

        result_set = rank_evidence([m_no_details, m_with_details])
        assert result_set[0].evidence_id == "ev-det"
        assert result_set[0].ranking_score > result_set[1].ranking_score

    def test_conflicting_detail_contribution(self):
        """Test 8: Conflicting details boost contradiction specificity score."""
        m_detailed_conflict = _make_match(
            "ev-det-con",
            relationship=MatchRelationship.CONTRADICTS,
            conflicting_details=["Amount mismatch ₹10,000 vs ₹6,000", "Cutoff mismatch 2024 vs 2019"],
        )
        m_bare_conflict = _make_match(
            "ev-bare-con",
            relationship=MatchRelationship.CONTRADICTS,
            conflicting_details=[],
        )

        result_set = rank_evidence([m_bare_conflict, m_detailed_conflict])
        assert result_set[0].evidence_id == "ev-det-con"
        assert result_set[0].ranking_score > result_set[1].ranking_score

    def test_missing_detail_penalty(self):
        """Test 9: Missing material details incur a penalty on detail score."""
        m_complete = _make_match("ev-comp", missing_details=[])
        m_incomplete = _make_match("ev-incomp", missing_details=["Missing installment count", "Missing cutoff date"])

        result_set = rank_evidence([m_incomplete, m_complete])
        assert result_set[0].evidence_id == "ev-comp"
        assert result_set[0].ranking_score > result_set[1].ranking_score


class TestDeterminismAndBoundaries:
    def test_deterministic_ranking(self):
        """Test 10: Repeated ranking calls on identical inputs yield identical outputs."""
        matches = [
            _make_match("ev-1", similarity_score=0.88),
            _make_match("ev-2", similarity_score=0.91),
            _make_match("ev-3", similarity_score=0.75),
        ]
        res1 = rank_evidence(matches)
        res2 = rank_evidence(matches)

        assert [r.evidence_id for r in res1] == [r.evidence_id for r in res2]
        assert [r.ranking_score for r in res1] == [r.ranking_score for r in res2]

    def test_ranking_score_boundaries(self):
        """Test 11: All ranking scores are strictly bounded in [0.0, 1.0]."""
        matches = [
            _make_match("ev-1", similarity_score=1.0, confidence=1.0, matched_details=["a", "b", "c"]),
            _make_match("ev-2", relationship=MatchRelationship.NOT_RELEVANT, similarity_score=0.0, confidence=0.0),
        ]
        result_set = rank_evidence(matches)
        for r in result_set:
            assert 0.0 <= r.ranking_score <= 1.0

    def test_tie_handling_deterministic_by_evidence_id(self):
        """Test 12: Matches with identical scores break ties deterministically by evidence_id ascending."""
        m_b = _make_match("ev-beta", similarity_score=0.80, confidence=0.90)
        m_a = _make_match("ev-alpha", similarity_score=0.80, confidence=0.90)

        result_set = rank_evidence([m_b, m_a])
        # ev-alpha precedes ev-beta alphabetically
        assert result_set[0].evidence_id == "ev-alpha"
        assert result_set[1].evidence_id == "ev-beta"


class TestProvenanceAndMetadata:
    def test_provenance_preservation(self):
        """Test 13: Complete provenance fields retained in RankedEvidence."""
        m = _make_match(
            "ev-1",
            scheme="PM-KISAN",
            source_id="PMK_2020_GUIDELINES",
            published_date="2020-02-01",
            effective_date="2018-12-01",
            version_label="2020 Revised",
            authority_tier=1,
            start_page=3,
            end_page=4,
        )
        (ranked,) = rank_evidence([m])

        assert ranked.scheme == "PM-KISAN"
        assert ranked.source_id == "PMK_2020_GUIDELINES"
        assert ranked.published_date == "2020-02-01"
        assert ranked.effective_date == "2018-12-01"
        assert ranked.version_label == "2020 Revised"
        assert ranked.authority_tier == 1
        assert ranked.start_page == 3
        assert ranked.end_page == 4

    def test_missing_metadata_handling(self):
        """Test 14: Matches with None provenance fields are handled cleanly."""
        m = _make_match(
            "ev-1",
            scheme=None,
            source_id=None,
            published_date=None,
            effective_date=None,
            version_label=None,
            authority_tier=None,
            start_page=None,
            end_page=None,
        )
        (ranked,) = rank_evidence([m])
        assert ranked.scheme is None
        assert ranked.source_id is None
        assert ranked.authority_tier is None


class TestValidationAndErrorHandling:
    def test_duplicate_evidence_id_handling(self):
        """Test 15: Duplicate evidence IDs for the same claim raise DuplicateEvidenceError."""
        m1 = _make_match("ev-dupe")
        m2 = _make_match("ev-dupe")
        with pytest.raises(DuplicateEvidenceError, match="Duplicate evidence ID"):
            rank_evidence([m1, m2])

    def test_mismatched_claim_id_handling(self):
        """Test 16: Matches with differing claim IDs raise MismatchedClaimError."""
        m1 = _make_match("ev-1", claim_id="claim-A")
        m2 = _make_match("ev-2", claim_id="claim-B")
        with pytest.raises(MismatchedClaimError, match="Mismatched claim IDs"):
            rank_evidence([m1, m2])

    def test_empty_input_handling(self):
        """Test 17: Empty input returns empty RankedEvidenceSet without error."""
        res = rank_evidence([])
        assert len(res) == 0
        assert res.ranked_evidence == []
        assert res.supporting == []
        assert res.contradicting == []
        assert res.other == []

    def test_invalid_numerical_scores(self):
        """Test invalid NaN/Inf scores."""
        m_nan_sim = _make_match("ev-1", similarity_score=float("nan"))
        with pytest.raises(InvalidRankingScoreError, match="Invalid similarity_score"):
            rank_evidence([m_nan_sim])

        m_bad_conf = _make_match("ev-2", confidence=1.5)
        with pytest.raises(InvalidRankingScoreError, match="Invalid confidence"):
            rank_evidence([m_bad_conf])

    def test_invalid_ranker_config(self):
        """Test 21: Config weights must sum to 1.0 and be non-negative."""
        with pytest.raises(InvalidRankerConfigError, match="must sum to 1.0"):
            EvidenceRankerConfig(relationship_weight=0.5, similarity_weight=0.5, detail_weight=0.5)

        with pytest.raises(InvalidRankerConfigError, match="non-negative"):
            EvidenceRankerConfig(relationship_weight=-0.2, similarity_weight=0.7, detail_weight=0.5)


class TestBatchProcessing:
    def test_batch_claim_isolation(self):
        """Test 18: Each ranked evidence item remains mapped to its exact claim."""
        m_c1 = _make_match("ev-1", claim_id="claim-1")
        m_c2 = _make_match("ev-2", claim_id="claim-2")

        batch_input = {"claim-1": [m_c1], "claim-2": [m_c2]}
        batch_results = rank_evidence_batch(batch_input)

        assert "claim-1" in batch_results
        assert "claim-2" in batch_results
        assert batch_results["claim-1"][0].claim_id == "claim-1"
        assert batch_results["claim-1"][0].evidence_id == "ev-1"
        assert batch_results["claim-2"][0].claim_id == "claim-2"
        assert batch_results["claim-2"][0].evidence_id == "ev-2"

    def test_batch_input_order_preservation(self):
        """Test 19: Order of claims in batch input is maintained."""
        batch_input = [
            ("claim-Z", [_make_match("ev-z", claim_id="claim-Z")]),
            ("claim-A", [_make_match("ev-a", claim_id="claim-A")]),
            ("claim-M", [_make_match("ev-m", claim_id="claim-M")]),
        ]
        results = rank_evidence_batch(batch_input)
        assert list(results.keys()) == ["claim-Z", "claim-A", "claim-M"]


class TestExplanations:
    def test_ranking_explanation_accuracy(self):
        """Test 20: Human-readable explanations reflect actual fields."""
        m_sup = _make_match(
            "ev-sup",
            relationship=MatchRelationship.SUPPORTS,
            confidence=0.98,
            similarity_score=0.92,
            matched_details=["₹6,000", "farmers"],
            missing_details=["3 installments"],
        )
        (ranked,) = rank_evidence([m_sup])
        reasons_text = " ".join(ranked.ranking_reasons)

        assert "Directly supports" in reasons_text
        assert "confidence 0.98" in reasons_text
        assert "Strong semantic retrieval similarity (0.92)" in reasons_text
        assert "2 explicitly matching detail(s)" in reasons_text
        assert "Omits detail(s)" in reasons_text


class TestExportsAndRegressions:
    def test_package_exports_c5(self):
        """Test 22: C5 symbols exported from verity.retrieval."""
        from verity.retrieval import (
            RankedEvidence,
            RankedEvidenceSet,
            EvidenceRankerConfig,
            EvidenceRanker,
            rank_evidence,
            rank_evidence_batch,
            get_evidence_ranker,
            RankerError,
            MismatchedClaimError,
            DuplicateEvidenceError,
            InvalidRankingScoreError,
            InvalidRankerConfigError,
        )
        assert RankedEvidence is not None
        assert RankedEvidenceSet is not None
        assert EvidenceRanker is not None
        assert rank_evidence is not None

    def test_regressions_b1_b6_and_c1_c4(self):
        """Test 23: Previous module APIs remain intact."""
        from verity.ingestion import load_document, embed_chunks
        from verity.retrieval import VectorStore, retrieve_evidence
        from verity.claims import extract_claims, classify_claim, match_claim_evidence

        assert load_document is not None
        assert embed_chunks is not None
        assert VectorStore is not None
        assert retrieve_evidence is not None
        assert extract_claims is not None
        assert classify_claim is not None
        assert match_claim_evidence is not None
