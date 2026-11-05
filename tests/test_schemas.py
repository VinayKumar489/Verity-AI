"""
tests/test_schemas.py
~~~~~~~~~~~~~~~~~~~~~
Pytest suite validating the Pydantic v2 schemas in verity/schemas.py.

Covers
------
- Label enum membership and string values
- Claim construction and immutability
- EvidencePassage field validation and defaults
- NLIResult range validation
- ClaimVerdict assembly
- ProvenanceRecord timestamp auto-population
- VerificationReport construction
- Cross-field / edge-case correctness
"""
from __future__ import annotations

import pytest
from datetime import date, datetime

from verity.schemas import (
    Claim,
    ClaimVerdict,
    EvidencePassage,
    Label,
    NLIRelation,
    NLIResult,
    ProvenanceRecord,
    VerificationReport,
)


# ── Label ─────────────────────────────────────────────────────────────────────

class TestLabel:
    def test_all_five_values_exist(self):
        expected = {"Supported", "Refuted", "Insufficient", "Conflicting", "Outdated"}
        actual = {m.value for m in Label}
        assert actual == expected, f"Label enum must have exactly these values: {expected}"

    def test_label_is_string_subclass(self):
        assert isinstance(Label.SUPPORTED, str)

    def test_label_comparison_by_value(self):
        assert Label.REFUTED == "Refuted"

    def test_no_extra_labels(self):
        assert len(Label) == 5, "Only five labels are allowed"


# ── NLIRelation ───────────────────────────────────────────────────────────────

class TestNLIRelation:
    def test_three_relations(self):
        assert {r.value for r in NLIRelation} == {"entail", "contradict", "neutral"}


# ── Claim ─────────────────────────────────────────────────────────────────────

class TestClaim:
    def _make(self, **kwargs) -> Claim:
        defaults = dict(text="PM-KISAN provides Rs 6000 per year.", source_answer_id="ans-001")
        return Claim(**(defaults | kwargs))

    def test_valid_claim(self):
        c = self._make()
        assert c.text.startswith("PM-KISAN")
        assert c.source_answer_id == "ans-001"

    def test_auto_uuid(self):
        c1 = self._make()
        c2 = self._make()
        assert c1.id != c2.id  # each gets a fresh UUID

    def test_explicit_id(self):
        c = self._make(id="claim-42")
        assert c.id == "claim-42"

    def test_text_too_short_raises(self):
        with pytest.raises(Exception):
            self._make(text="Hi")  # min_length=5

    def test_missing_source_answer_id_raises(self):
        with pytest.raises(Exception):
            Claim(text="Some valid claim text.")  # source_answer_id required

    def test_immutability(self):
        c = self._make()
        with pytest.raises(Exception):
            c.text = "mutated"  # frozen=True


# ── EvidencePassage ───────────────────────────────────────────────────────────

class TestEvidencePassage:
    def _make(self, **kwargs) -> EvidencePassage:
        defaults = dict(text="The scheme was launched in 2019.", doc_id="doc-1")
        return EvidencePassage(**(defaults | kwargs))

    def test_valid_passage(self):
        p = self._make()
        assert p.doc_id == "doc-1"

    def test_defaults(self):
        p = self._make()
        assert p.authority_score == 0.0
        assert p.rerank_score == 0.0
        assert p.url is None
        assert p.page is None

    def test_authority_score_bounds_low(self):
        with pytest.raises(Exception):
            self._make(authority_score=-0.1)

    def test_authority_score_bounds_high(self):
        with pytest.raises(Exception):
            self._make(authority_score=1.1)

    def test_valid_scores_at_boundary(self):
        p = self._make(authority_score=0.0, retrieval_score=0.0, rerank_score=0.0)
        assert p.authority_score == 0.0

    def test_page_must_be_positive(self):
        with pytest.raises(Exception):
            self._make(page=0)

    def test_dates_accepted(self):
        p = self._make(
            published_date=date(2022, 1, 15),
            effective_date=date(2022, 4, 1),
        )
        assert p.published_date.year == 2022

    def test_domain_field(self):
        p = self._make(domain="nic.in")
        assert p.domain == "nic.in"

    def test_empty_text_raises(self):
        with pytest.raises(Exception):
            self._make(text="")


# ── NLIResult ─────────────────────────────────────────────────────────────────

class TestNLIResult:
    def test_valid_entail(self):
        r = NLIResult(relation=NLIRelation.ENTAIL, score=0.95)
        assert r.relation == NLIRelation.ENTAIL

    def test_score_above_one_raises(self):
        with pytest.raises(Exception):
            NLIResult(relation=NLIRelation.NEUTRAL, score=1.01)

    def test_score_below_zero_raises(self):
        with pytest.raises(Exception):
            NLIResult(relation=NLIRelation.CONTRADICT, score=-0.01)

    def test_boundary_scores(self):
        r0 = NLIResult(relation=NLIRelation.NEUTRAL, score=0.0)
        r1 = NLIResult(relation=NLIRelation.ENTAIL, score=1.0)
        assert r0.score == 0.0
        assert r1.score == 1.0


# ── ClaimVerdict ──────────────────────────────────────────────────────────────

class TestClaimVerdict:
    def _claim(self) -> Claim:
        return Claim(text="Scheme gives Rs 2 lakh insurance.", source_answer_id="ans-1")

    def test_valid_verdict(self):
        cv = ClaimVerdict(
            claim=self._claim(),
            label=Label.SUPPORTED,
            confidence=0.9,
        )
        assert cv.label == Label.SUPPORTED
        assert cv.evidence == []

    def test_confidence_out_of_range(self):
        with pytest.raises(Exception):
            ClaimVerdict(claim=self._claim(), label=Label.REFUTED, confidence=1.5)

    def test_temporal_flags_default_empty(self):
        cv = ClaimVerdict(claim=self._claim(), label=Label.OUTDATED, confidence=0.6)
        assert cv.temporal_flags == []

    def test_temporal_flags_populated(self):
        cv = ClaimVerdict(
            claim=self._claim(),
            label=Label.OUTDATED,
            confidence=0.7,
            temporal_flags=["evidence published before 2020 amendment"],
        )
        assert len(cv.temporal_flags) == 1

    def test_all_five_labels_accepted(self):
        for lbl in Label:
            cv = ClaimVerdict(claim=self._claim(), label=lbl, confidence=0.5)
            assert cv.label == lbl

    def test_evidence_list_accepts_passages(self):
        p = EvidencePassage(text="Official text.", doc_id="d1")
        cv = ClaimVerdict(
            claim=self._claim(),
            label=Label.INSUFFICIENT,
            confidence=0.3,
            evidence=[p],
        )
        assert len(cv.evidence) == 1


# ── ProvenanceRecord ──────────────────────────────────────────────────────────

class TestProvenanceRecord:
    def _make(self, **kwargs) -> ProvenanceRecord:
        defaults = dict(
            claim_id="c-1",
            source="rag",
            document="PM-KISAN Guidelines 2023",
            passage_id="p-1",
            exact_quote="All farmers receive Rs 6000 per year.",
            verdict=Label.SUPPORTED,
        )
        return ProvenanceRecord(**(defaults | kwargs))

    def test_valid_record(self):
        r = self._make()
        assert r.verdict == Label.SUPPORTED
        assert isinstance(r.timestamp, datetime)

    def test_timestamp_auto_set(self):
        before = datetime.utcnow()
        r = self._make()
        after = datetime.utcnow()
        assert before <= r.timestamp <= after

    def test_empty_exact_quote_raises(self):
        with pytest.raises(Exception):
            self._make(exact_quote="")

    def test_all_labels_accepted(self):
        for lbl in Label:
            r = self._make(verdict=lbl)
            assert r.verdict == lbl


# ── VerificationReport ────────────────────────────────────────────────────────

class TestVerificationReport:
    def _verdict(self) -> ClaimVerdict:
        return ClaimVerdict(
            claim=Claim(text="Scheme covers all farmers.", source_answer_id="a1"),
            label=Label.SUPPORTED,
            confidence=0.85,
        )

    def test_valid_empty_verdicts(self):
        rpt = VerificationReport(
            query="What does PM-KISAN offer?",
            llm_answer="PM-KISAN offers Rs 6000 per year to farmers.",
        )
        assert rpt.verdicts == []
        assert isinstance(rpt.run_id, str)

    def test_with_verdicts(self):
        rpt = VerificationReport(
            query="Eligibility for PMAY?",
            llm_answer="PMAY is for urban poor.",
            verdicts=[self._verdict()],
        )
        assert len(rpt.verdicts) == 1

    def test_run_id_unique(self):
        r1 = VerificationReport(query="q", llm_answer="a")
        r2 = VerificationReport(query="q", llm_answer="a")
        assert r1.run_id != r2.run_id

    def test_empty_query_raises(self):
        with pytest.raises(Exception):
            VerificationReport(query="", llm_answer="some answer")

    def test_empty_llm_answer_raises(self):
        with pytest.raises(Exception):
            VerificationReport(query="some question", llm_answer="")
