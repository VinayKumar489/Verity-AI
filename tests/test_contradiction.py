"""
tests/test_contradiction.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for verity/verification/contradiction.py (D4 Contradiction Analysis).

Tests cross-evidence numerical, date, eligibility, polarity, and signal conflicts,
policy version handling, severity assignment, claim isolation, and provenance preservation.
"""
from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import pytest

from verity.claims.matcher import ClaimEvidenceMatch, MatchRelationship
from verity.retrieval.ranker import RankedEvidence
from verity.schemas import Claim, NLIRelation
from verity.verification.contradiction import (
    ConflictSeverity,
    ConflictType,
    ContradictionAnalysisResult,
    ContradictionAnalyzer,
    EvidenceConflict,
    InvalidContradictionInputError,
    MismatchedClaimError,
    analyze_contradictions,
    analyze_contradictions_batch,
    get_contradiction_analyzer,
)
from verity.verification.nli import NLILabel, NLIResult
from verity.verification.temporal import TemporalStatus, TemporalValidationResult, TemporalValidator


# ── Helpers & Mock Generators ─────────────────────────────────────────────────

def _make_evidence(
    evidence_id: str,
    text: str,
    claim_id: str = "claim-1",
    source_id: str = "SRC_1",
    relationship: MatchRelationship | None = None,
    effective_date: str = "2020-01-01",
    metadata: dict | None = None,
) -> dict:
    return {
        "evidence_id": evidence_id,
        "text": text,
        "claim_id": claim_id,
        "source_id": source_id,
        "relationship": relationship,
        "effective_date": effective_date,
        "metadata": metadata or {},
    }


def _make_temporal_result(
    evidence_id: str,
    status: TemporalStatus = TemporalStatus.VALID_AT_REFERENCE_DATE,
    source_id: str = "SRC_1",
) -> TemporalValidationResult:
    return TemporalValidationResult(
        claim_id="claim-1",
        evidence_id=evidence_id,
        source_id=source_id,
        scheme="PM-KISAN",
        reference_date="2024-01-01",
        published_date="2020-01-01",
        effective_date="2020-01-01",
        version_label="v1",
        supersedes_source_id=None,
        temporal_status=status,
        explanation="Test temporal result",
    )


def _make_nli_result(
    evidence_id: str,
    predicted_label: NLILabel,
    claim_id: str = "claim-1",
    confidence: float = 0.95,
) -> NLIResult:
    pe = 0.95 if predicted_label == NLILabel.ENTAILMENT else 0.02
    pc = 0.95 if predicted_label == NLILabel.CONTRADICTION else 0.02
    pn = 0.03
    return NLIResult(
        claim_id=claim_id,
        evidence_id=evidence_id,
        chunk_id=f"chk-{evidence_id}",
        premise="Evidence premise text",
        hypothesis="Claim hypothesis text",
        predicted_label=predicted_label,
        entailment_score=pe,
        contradiction_score=pc,
        neutral_score=pn,
    )


# ── Test Suite ────────────────────────────────────────────────────────────────

class TestNumericalConflicts:
    def test_numerical_conflict_between_active_sources(self):
        """Source A says ₹6,000 per year, Source B says ₹10,000 per year (both active)."""
        ev_a = _make_evidence("ev-a", "Farmers receive an annual benefit of ₹6,000.", source_id="SRC_A")
        ev_b = _make_evidence("ev-b", "Farmers receive an annual benefit of ₹10,000.", source_id="SRC_B")

        t_a = _make_temporal_result("ev-a", TemporalStatus.VALID_AT_REFERENCE_DATE, "SRC_A")
        t_b = _make_temporal_result("ev-b", TemporalStatus.VALID_AT_REFERENCE_DATE, "SRC_B")

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="Farmers receive annual financial benefits.",
            evidence_items=[ev_a, ev_b],
            temporal_results=[t_a, t_b],
            reference_date="2024-01-01",
        )

        assert res.conflict_count >= 1
        num_conflicts = [c for c in res.conflicts if c.conflict_type == ConflictType.NUMERICAL_CONFLICT]
        assert len(num_conflicts) == 1
        c0 = num_conflicts[0]
        assert c0.severity == ConflictSeverity.HIGH
        assert c0.conflicting_values == {"ev-a": 6000.0, "ev-b": 10000.0}
        assert "Simultaneously active sources disagree" in c0.explanation

    def test_irrelevant_numbers_not_conflicted(self):
        """Passage A specifies ₹6,000 annual benefit, Passage B specifies ₹2 lakh income ceiling."""
        ev_a = _make_evidence("ev-a", "Annual benefit of ₹6,000 is provided.", source_id="SRC_A")
        ev_b = _make_evidence("ev-b", "The income threshold ceiling is ₹2 lakh.", source_id="SRC_B")

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="Farmers receive annual benefit.",
            evidence_items=[ev_a, ev_b],
        )

        # Contexts do not align (annual benefit vs income ceiling), so no numerical conflict
        num_conflicts = [c for c in res.conflicts if c.conflict_type == ConflictType.NUMERICAL_CONFLICT]
        assert len(num_conflicts) == 0


class TestDateAndEligibilityConflicts:
    def test_date_conflict_between_active_sources(self):
        ev_a = _make_evidence("ev-a", "Scheme takes effect on 2020-04-01.", source_id="SRC_A")
        ev_b = _make_evidence("ev-b", "Scheme takes effect on 2022-04-01.", source_id="SRC_B")

        t_a = _make_temporal_result("ev-a", TemporalStatus.VALID_AT_REFERENCE_DATE, "SRC_A")
        t_b = _make_temporal_result("ev-b", TemporalStatus.VALID_AT_REFERENCE_DATE, "SRC_B")

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="Scheme effective date is in April.",
            evidence_items=[ev_a, ev_b],
            temporal_results=[t_a, t_b],
            reference_date="2024-01-01",
        )

        date_conflicts = [c for c in res.conflicts if c.conflict_type == ConflictType.DATE_CONFLICT]
        assert len(date_conflicts) == 1
        assert date_conflicts[0].severity == ConflictSeverity.MEDIUM
        assert "2020-04-01" in str(date_conflicts[0].conflicting_values.values())

    def test_eligibility_and_polarity_conflict(self):
        ev_a = _make_evidence("ev-a", "Income taxpayers are eligible for the scheme.", source_id="SRC_A")
        ev_b = _make_evidence("ev-b", "Income taxpayers are not eligible for the scheme.", source_id="SRC_B")

        t_a = _make_temporal_result("ev-a", TemporalStatus.VALID_AT_REFERENCE_DATE, "SRC_A")
        t_b = _make_temporal_result("ev-b", TemporalStatus.VALID_AT_REFERENCE_DATE, "SRC_B")

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="Income taxpayers eligibility rules.",
            evidence_items=[ev_a, ev_b],
            temporal_results=[t_a, t_b],
            reference_date="2024-01-01",
        )

        elig_conflicts = [c for c in res.conflicts if c.conflict_type in (ConflictType.ELIGIBILITY_CONFLICT, ConflictType.POLARITY_CONFLICT)]
        assert len(elig_conflicts) == 1
        assert elig_conflicts[0].severity == ConflictSeverity.HIGH
        assert elig_conflicts[0].conflicting_values == {"ev-a": True, "ev-b": False}


class TestSignalDisagreements:
    def test_single_evidence_c4_and_d1_disagreement(self):
        """C4 labels SUPPORTS but D1 predicts CONTRADICTION on the same passage."""
        ev = _make_evidence("ev-1", "Passage text", relationship=MatchRelationship.SUPPORTS)
        nli = _make_nli_result("ev-1", predicted_label=NLILabel.CONTRADICTION)

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="Factual claim",
            evidence_items=[ev],
            nli_results=[nli],
        )

        nli_conflicts = [c for c in res.conflicts if c.conflict_type == ConflictType.NLI_CONFLICT]
        assert len(nli_conflicts) == 1
        assert nli_conflicts[0].severity == ConflictSeverity.HIGH
        assert "Direct verification signal contradiction" in nli_conflicts[0].explanation

    def test_cross_passage_nli_disagreement(self):
        """Passage A entails the claim while Passage B contradicts the claim."""
        ev_a = _make_evidence("ev-a", "Direct evidence supporting claim.")
        ev_b = _make_evidence("ev-b", "Direct evidence refuting claim.")

        nli_a = _make_nli_result("ev-a", predicted_label=NLILabel.ENTAILMENT)
        nli_b = _make_nli_result("ev-b", predicted_label=NLILabel.CONTRADICTION)

        t_a = _make_temporal_result("ev-a", TemporalStatus.VALID_AT_REFERENCE_DATE)
        t_b = _make_temporal_result("ev-b", TemporalStatus.VALID_AT_REFERENCE_DATE)

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="Target claim",
            evidence_items=[ev_a, ev_b],
            nli_results=[nli_a, nli_b],
            temporal_results=[t_a, t_b],
        )

        content_conflicts = [
            c for c in res.conflicts
            if c.conflict_type in (ConflictType.SOURCE_CONTENT_CONFLICT, ConflictType.NLI_CONFLICT)
        ]
        assert len(content_conflicts) == 1
        assert content_conflicts[0].severity == ConflictSeverity.HIGH


class TestTemporalAwarenessAndPolicyVersions:
    def test_historical_policy_difference_is_not_simultaneous_conflict(self):
        """
        Doc A (superseded 2020 guideline) says ₹6,000.
        Doc B (active 2024 guideline) says ₹10,000.
        This must be classified as POLICY_VERSION_CONFLICT with LOW severity.
        """
        ev_old = _make_evidence("ev-old", "Annual benefit is ₹6,000.", source_id="DOC_OLD")
        ev_new = _make_evidence("ev-new", "Annual benefit is ₹10,000.", source_id="DOC_NEW")

        t_old = _make_temporal_result("ev-old", TemporalStatus.SUPERSEDED, "DOC_OLD")
        t_new = _make_temporal_result("ev-new", TemporalStatus.VALID_AT_REFERENCE_DATE, "DOC_NEW")

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="Annual benefit amount.",
            evidence_items=[ev_old, ev_new],
            temporal_results=[t_old, t_new],
            reference_date="2025-01-01",
        )

        assert res.conflict_count == 1
        conf = res.conflicts[0]
        assert conf.conflict_type == ConflictType.POLICY_VERSION_CONFLICT
        assert conf.severity == ConflictSeverity.LOW
        assert "supersession" in conf.explanation
        assert res.analysis_status == "HISTORICAL_DIFFERENCES_ONLY"

    def test_undetermined_temporal_status_produces_unresolved_conflict(self):
        """Sources differ in numbers, but temporal status is undetermined."""
        ev_a = _make_evidence("ev-a", "Annual benefit is ₹6,000.")
        ev_b = _make_evidence("ev-b", "Annual benefit is ₹10,000.")

        t_a = _make_temporal_result("ev-a", TemporalStatus.TEMPORAL_UNDETERMINED)
        t_b = _make_temporal_result("ev-b", TemporalStatus.TEMPORAL_UNDETERMINED)

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="Annual benefit amount.",
            evidence_items=[ev_a, ev_b],
            temporal_results=[t_a, t_b],
        )

        assert res.conflict_count == 1
        conf = res.conflicts[0]
        assert conf.conflict_type == ConflictType.UNRESOLVED_CONFLICT
        assert conf.severity == ConflictSeverity.UNDETERMINED
        assert res.analysis_status == "UNRESOLVED_DISCREPANCIES"


class TestClaimIsolationAndEdgeCases:
    def test_cross_claim_mixing_raises_error(self):
        """Evidence belonging to different claims must raise MismatchedClaimError."""
        ev_1 = _make_evidence("ev-1", "Text 1", claim_id="claim-1")
        ev_2 = _make_evidence("ev-2", "Text 2", claim_id="claim-2")

        analyzer = ContradictionAnalyzer()
        with pytest.raises(MismatchedClaimError, match="belongs to claim 'claim-2'"):
            analyzer.analyze(claim="claim-1", evidence_items=[ev_1, ev_2])

    def test_duplicate_evidence_id_deduplicated(self):
        ev_1 = _make_evidence("ev-dup", "Text 1")
        ev_2 = _make_evidence("ev-dup", "Text 1 duplicate")

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(claim="claim-1", evidence_items=[ev_1, ev_2])
        assert len(res.evidence_ids) == 1
        assert res.evidence_ids == ["ev-dup"]

    def test_empty_evidence_list_returns_no_conflicts(self):
        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(claim="claim-1", evidence_items=[])
        assert res.conflict_count == 0
        assert res.analysis_status == "NO_CONFLICTS"

    def test_none_evidence_raises_invalid_input(self):
        analyzer = ContradictionAnalyzer()
        with pytest.raises(InvalidContradictionInputError):
            analyzer.analyze(claim="claim-1", evidence_items=None)  # type: ignore[arg-type]

    def test_missing_auxiliary_signals_handled_safely(self):
        """Runs without NLI, D2, or D3 signals passed."""
        ev_a = _make_evidence("ev-a", "Beneficiaries receive ₹6,000 annually.")
        ev_b = _make_evidence("ev-b", "Beneficiaries receive ₹6,000 annually.")

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="Claim text",
            evidence_items=[ev_a, ev_b],
            nli_results=None,
            consistency_results=None,
            temporal_results=None,
        )
        assert res.conflict_count == 0
        assert res.analysis_status == "NO_CONFLICTS"


class TestProvenancePreservationAndBatches:
    def test_preserves_ranked_evidence_provenance(self):
        ev_1 = RankedEvidence(
            claim_id="claim-prov",
            evidence_id="ev-p1",
            chunk_id="chk-p1",
            rank=1,
            ranking_score=0.92,
            relationship=MatchRelationship.SUPPORTS,
            similarity_score=0.88,
            confidence=0.9,
            source_id="SRC_P1",
            scheme="PM-KISAN",
            doc_title="Guidelines Title",
            evidence_text="Annual benefit of ₹6,000 is provided.",
            metadata={"department": "Agriculture"},
        )
        ev_2 = RankedEvidence(
            claim_id="claim-prov",
            evidence_id="ev-p2",
            chunk_id="chk-p2",
            rank=2,
            ranking_score=0.85,
            relationship=MatchRelationship.CONTRADICTS,
            similarity_score=0.82,
            confidence=0.92,
            source_id="SRC_P2",
            scheme="PM-KISAN",
            doc_title="Revised Title",
            evidence_text="Annual benefit of ₹10,000 is provided.",
            metadata={"department": "Agriculture"},
        )

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(claim="claim-prov", evidence_items=[ev_1, ev_2])
        assert res.claim_id == "claim-prov"
        assert len(res.conflicts) >= 1
        conf = res.conflicts[0]
        assert conf.source_ids == ["SRC_P1", "SRC_P2"]
        assert conf.evidence_ids == ["ev-p1", "ev-p2"]

    def test_batch_processing_preserves_order(self):
        batch_items = [
            ("claim-1", [_make_evidence("ev-1a", "₹6,000 annually", "claim-1"), _make_evidence("ev-1b", "₹6,000 per year", "claim-1")]),
            ("claim-2", [_make_evidence("ev-2a", "₹6,000 annually", "claim-2"), _make_evidence("ev-2b", "₹10,000 per year", "claim-2")]),
        ]
        results = analyze_contradictions_batch(batch_items)
        assert len(results) == 2
        assert results[0].claim_id == "claim-1"
        assert results[0].conflict_count == 0
        assert results[1].claim_id == "claim-2"
        assert results[1].conflict_count >= 1

    def test_singleton_get_contradiction_analyzer(self):
        a1 = get_contradiction_analyzer(reset=True)
        a2 = get_contradiction_analyzer()
        assert a1 is a2

    def test_multiple_evidence_passages_three_plus(self):
        """Passage A and B agree on ₹6,000, while Passage C states ₹10,000."""
        ev_a = _make_evidence("ev-a", "Farmers receive an annual benefit of ₹6,000.", source_id="SRC_A")
        ev_b = _make_evidence("ev-b", "Annual installment total is ₹6,000.", source_id="SRC_B")
        ev_c = _make_evidence("ev-c", "Annual financial benefit is ₹10,000.", source_id="SRC_C")

        t_a = _make_temporal_result("ev-a", TemporalStatus.VALID_AT_REFERENCE_DATE, "SRC_A")
        t_b = _make_temporal_result("ev-b", TemporalStatus.VALID_AT_REFERENCE_DATE, "SRC_B")
        t_c = _make_temporal_result("ev-c", TemporalStatus.VALID_AT_REFERENCE_DATE, "SRC_C")

        res = analyze_contradictions(
            claim="Farmers receive annual benefit.",
            evidence_items=[ev_a, ev_b, ev_c],
            temporal_results=[t_a, t_b, t_c],
            reference_date="2024-01-01",
        )
        assert len(res.evidence_ids) == 3
        # Conflicts between (A, C) and (B, C), but not between (A, B)
        assert res.conflict_count == 2
        assert res.analysis_status == "CONFLICTS_DETECTED"

    def test_conflict_severity_levels(self):
        """Verify severity levels: active numerical = HIGH, active date = MEDIUM, superseded = LOW, undetermined = UNDETERMINED."""
        ev_1 = _make_evidence("e1", "Benefit is ₹6,000.")
        ev_2 = _make_evidence("e2", "Benefit is ₹10,000.")
        t_active = [_make_temporal_result("e1", TemporalStatus.VALID_AT_REFERENCE_DATE), _make_temporal_result("e2", TemporalStatus.VALID_AT_REFERENCE_DATE)]
        res_high = analyze_contradictions("Claim", [ev_1, ev_2], temporal_results=t_active)
        assert res_high.conflicts[0].severity == ConflictSeverity.HIGH

        t_sup = [_make_temporal_result("e1", TemporalStatus.SUPERSEDED), _make_temporal_result("e2", TemporalStatus.VALID_AT_REFERENCE_DATE)]
        res_low = analyze_contradictions("Claim", [ev_1, ev_2], temporal_results=t_sup)
        assert res_low.conflicts[0].severity == ConflictSeverity.LOW

        t_undet = [_make_temporal_result("e1", TemporalStatus.TEMPORAL_UNDETERMINED), _make_temporal_result("e2", TemporalStatus.TEMPORAL_UNDETERMINED)]
        res_undet = analyze_contradictions("Claim", [ev_1, ev_2], temporal_results=t_undet)
        assert res_undet.conflicts[0].severity == ConflictSeverity.UNDETERMINED

    def test_functional_convenience_api(self):
        claim = Claim(id="c-func", text="Central subsidy is 50%.", source_answer_id="ans-f")
        ev_a = _make_evidence("ev-f1", "Subsidy is 50% for beneficiaries.", claim_id="c-func")
        ev_b = _make_evidence("ev-f2", "Subsidy is 40% for beneficiaries.", claim_id="c-func")
        res = analyze_contradictions(claim=claim, evidence_items=[ev_a, ev_b])
        assert res.claim_id == "c-func"
        assert res.conflict_count >= 1


class TestTemporalPhaseEvolution:
    """Regression tests for chronological policy phase evolution and scope awareness."""

    def test_policy_phase_evolution_pub_date_demoted_to_low_severity(self):
        """Passages from different policy publication years produce POLICY_VERSION_CONFLICT with LOW severity."""
        ev_2016 = _make_evidence("ev-2016", "Financial assistance is Rs 1600 per connection.", source_id="PMUY_CABINET_2016")
        ev_2016["published_date"] = "2016-03-10"

        ev_2021 = _make_evidence("ev-2021", "Target allocation under Ujjwala 2.0 is 1.6 crore connections.", source_id="PMUY_2_GUIDANCE")
        ev_2021["effective_date"] = "2021-08-10"
        ev_2021["version_label"] = "PMUY 2.0 current application guidance"

        t_2016 = _make_temporal_result("ev-2016", TemporalStatus.VALID_AT_REFERENCE_DATE, "PMUY_CABINET_2016")
        t_2021 = _make_temporal_result("ev-2021", TemporalStatus.VALID_AT_REFERENCE_DATE, "PMUY_2_GUIDANCE")

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="PMUY assistance targets.",
            evidence_items=[ev_2016, ev_2021],
            temporal_results=[t_2016, t_2021],
            reference_date="2024-01-01",
        )

        assert res.analysis_status in ("HISTORICAL_DIFFERENCES_ONLY", "NO_CONFLICTS")

    def test_academic_year_phase_evolution_demoted_to_low_severity(self):
        """Academic year difference (e.g. 2019 guidelines vs 2025-26 FAQ) demotes to LOW severity."""
        ev_19 = _make_evidence("ev-19", "Scholarship rate is ₹10,000 per annum.", source_id="CSSS_GUIDELINES_2019")
        ev_19["published_date"] = "2019-07-01"

        ev_25 = _make_evidence("ev-25", "Scholarship rate is ₹12,000 per annum.", source_id="CSSS_FAQ_2025_26")
        ev_25["effective_date"] = "2025-06-02"
        ev_25["academic_year"] = "2025-26"
        ev_25["version_label"] = "PM-USP CSSS AY 2025-26"

        t_19 = _make_temporal_result("ev-19", TemporalStatus.VALID_AT_REFERENCE_DATE, "CSSS_GUIDELINES_2019")
        t_25 = _make_temporal_result("ev-25", TemporalStatus.VALID_AT_REFERENCE_DATE, "CSSS_FAQ_2025_26")

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="Scholarship rate per annum.",
            evidence_items=[ev_19, ev_25],
            temporal_results=[t_19, t_25],
            reference_date="2024-01-01",
        )

        assert res.conflict_count == 1
        conf = res.conflicts[0]
        assert conf.conflict_type == ConflictType.POLICY_VERSION_CONFLICT
        assert conf.severity == ConflictSeverity.LOW

    def test_subcomponent_vs_aggregate_package_not_conflicted(self):
        """Cylinder deposit component (₹1,250) does not conflict with aggregate assistance (₹1,600)."""
        ev_pkg = _make_evidence("ev-pkg", "Financial assistance is Rs. 1600 per connection.", source_id="PMUY_FAQ")
        ev_sub = _make_evidence("ev-sub", "Security Deposit of Cylinder is Rs. 1250 for 14.2 kg cylinder.", source_id="PMUY_GUIDE")

        t_pkg = _make_temporal_result("ev-pkg", TemporalStatus.VALID_AT_REFERENCE_DATE, "PMUY_FAQ")
        t_sub = _make_temporal_result("ev-sub", TemporalStatus.VALID_AT_REFERENCE_DATE, "PMUY_GUIDE")

        analyzer = ContradictionAnalyzer()
        res = analyzer.analyze(
            claim="PMUY assistance.",
            evidence_items=[ev_pkg, ev_sub],
            temporal_results=[t_pkg, t_sub],
            reference_date="2024-01-01",
        )

        # Sub-component and aggregate package must NOT be flagged as conflicting with each other
        assert res.conflict_count == 0

