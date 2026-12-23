"""
tests/test_temporal.py
~~~~~~~~~~~~~~~~~~~~~~
Unit tests for verity/verification/temporal.py (D3 Temporal & Policy-Version Module).

Validates temporal applicability, supersession chains, partial amendments,
date semantics, cycle detection, reference dates, and C5 provenance preservation.
"""
from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import pytest

from verity.claims.matcher import ClaimEvidenceMatch, MatchRelationship
from verity.ingestion.metadata import SourceMetadata
from verity.retrieval.ranker import RankedEvidence
from verity.schemas import Claim
from verity.verification.temporal import (
    CircularSupersessionError,
    PolicyVersionGraph,
    SourceVersionInfo,
    TemporalStatus,
    TemporalValidationResult,
    TemporalValidator,
    get_temporal_validator,
    parse_date_safe,
    resolve_source_version,
    validate_temporal,
    validate_temporal_batch,
)


# ── Fixtures & Mock Sources ───────────────────────────────────────────────────

def _make_source(
    source_id: str,
    scheme: str = "PM-KISAN",
    published_date: date | None = None,
    effective_date: date | None = None,
    supersedes_source_id: str | None = None,
    title: str = "Policy Guidelines",
    version_label: str = "v1.0",
    doc_type: str = "pdf",
    notes: str = "",
) -> SourceMetadata:
    return SourceMetadata(
        source_id=source_id,
        scheme=scheme,
        title=title,
        url="https://gov.in/doc.pdf",
        domain="gov.in",
        doc_type=doc_type,
        published_date=published_date,
        effective_date=effective_date,
        version_label=version_label,
        supersedes_source_id=supersedes_source_id,
        downloaded_date=date(2026, 11, 1),
        file_path=f"data/raw/{source_id}.pdf",
        authority_tier=1,
        notes=notes,
    )


# ── Test Suite ────────────────────────────────────────────────────────────────

class TestDateParsingAndSemantics:
    def test_parse_iso_date(self):
        assert parse_date_safe("2024-04-01") == date(2024, 4, 1)

    def test_parse_month_year(self):
        assert parse_date_safe("2024-04") == date(2024, 4, 1)

    def test_parse_year_only(self):
        assert parse_date_safe("2024") == date(2024, 1, 1)

    def test_parse_dmy_slashes_and_hyphens(self):
        assert parse_date_safe("01-04-2024") == date(2024, 4, 1)
        assert parse_date_safe("01/04/2024") == date(2024, 4, 1)

    def test_parse_date_object(self):
        d = date(2020, 3, 29)
        assert parse_date_safe(d) == d

    def test_parse_invalid_date_returns_none(self):
        assert parse_date_safe("not-a-date") is None
        assert parse_date_safe("") is None
        assert parse_date_safe(None) is None


class TestTemporalApplicabilityRules:
    def test_source_valid_at_reference_date(self):
        src = _make_source("SRC_1", effective_date=date(2020, 3, 29), published_date=date(2020, 3, 29))
        validator = TemporalValidator(sources=[src])

        ev = {"source_id": "SRC_1", "id": "ev-1"}
        res = validator.validate(ev, reference_date="2022-01-01")

        assert res.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE
        assert res.effective_date == "2020-03-29"

    def test_source_not_yet_effective(self):
        src = _make_source("SRC_FUTURE", effective_date=date(2025, 4, 1), published_date=date(2025, 1, 1))
        validator = TemporalValidator(sources=[src])

        ev = {"source_id": "SRC_FUTURE", "id": "ev-fut"}
        res = validator.validate(ev, reference_date="2024-01-01")

        assert res.temporal_status == TemporalStatus.NOT_YET_EFFECTIVE
        assert "prior to document publication" in res.explanation or "after reference date" in res.explanation

    def test_reference_date_between_publication_and_effective_date(self):
        """Document published on 2024-01-15, but effective date is 2024-04-01. Ref date is 2024-02-01."""
        src = _make_source("SRC_INTERIM", published_date=date(2024, 1, 15), effective_date=date(2024, 4, 1))
        validator = TemporalValidator(sources=[src])

        ev = {"source_id": "SRC_INTERIM", "id": "ev-int"}
        res = validator.validate(ev, reference_date="2024-02-01")

        assert res.temporal_status == TemporalStatus.NOT_YET_EFFECTIVE
        assert "does not take effect until" in res.explanation

    def test_reference_date_before_publication(self):
        """Reference date precedes document publication."""
        src = _make_source("SRC_2024", published_date=date(2024, 9, 1), effective_date=date(2024, 9, 1))
        validator = TemporalValidator(sources=[src])

        ev = {"source_id": "SRC_2024", "id": "ev-old"}
        res = validator.validate(ev, reference_date="2020-01-01")

        assert res.temporal_status == TemporalStatus.NOT_YET_EFFECTIVE
        assert "precedes document publication" in res.explanation or "prior to document publication" in res.explanation

    def test_missing_effective_date_with_publication_date(self):
        """Effective date is missing, publication date is in the past relative to ref date."""
        src = _make_source("SRC_NO_EFF", published_date=date(2020, 1, 1), effective_date=None)
        validator = TemporalValidator(sources=[src])

        ev = {"source_id": "SRC_NO_EFF", "id": "ev-noeff"}
        res = validator.validate(ev, reference_date="2022-01-01")

        # Must not fabricate effective date!
        assert res.temporal_status == TemporalStatus.TEMPORAL_UNDETERMINED
        assert "effective date is missing" in res.explanation

    def test_missing_both_dates(self):
        src = _make_source("SRC_NO_DATES", published_date=None, effective_date=None)
        validator = TemporalValidator(sources=[src])

        ev = {"source_id": "SRC_NO_DATES", "id": "ev-nodates"}
        res = validator.validate(ev, reference_date="2022-01-01")

        assert res.temporal_status == TemporalStatus.TEMPORAL_UNDETERMINED
        assert "lacks both" in res.explanation


class TestSupersessionAndLineage:
    def test_explicit_supersession_replaces_old_document(self):
        """PMAY-U 2021 was superseded by PMAY-U 2.0 in September 2024."""
        doc_old = _make_source("PMAY_2021", scheme="PMAY-U", effective_date=date(2021, 1, 1), published_date=date(2021, 1, 1))
        doc_new = _make_source(
            "PMAY_2024",
            scheme="PMAY-U",
            effective_date=date(2024, 9, 1),
            published_date=date(2024, 9, 1),
            supersedes_source_id="PMAY_2021",
            title="PMAY-U 2.0 Guidelines",
        )
        validator = TemporalValidator(sources=[doc_old, doc_new])

        ev_old = {"source_id": "PMAY_2021", "id": "ev-old"}

        # As of 2025, the 2021 document is SUPERSEDED
        res_2025 = validator.validate(ev_old, reference_date="2025-01-01")
        assert res_2025.temporal_status == TemporalStatus.SUPERSEDED
        assert "superseded by 'PMAY_2024'" in res_2025.explanation
        assert "PMAY_2024" in res_2025.related_source_ids

        # As of 2022, the 2021 document was VALID (replacement had not yet occurred)
        res_2022 = validator.validate(ev_old, reference_date="2022-01-01")
        assert res_2022.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

    def test_newer_document_without_supersession_does_not_supersede(self):
        """
        A newer document exists in the same scheme, but does NOT explicitly supersede the older one.
        Older document remains VALID_AT_REFERENCE_DATE.
        """
        doc_1 = _make_source("PMUY_2016", scheme="PMUY", effective_date=date(2016, 5, 1), published_date=date(2016, 3, 10))
        doc_2 = _make_source("PMUY_SUBSIDY_2025", scheme="PMUY", effective_date=date(2025, 4, 1), published_date=date(2025, 8, 8), supersedes_source_id=None)

        validator = TemporalValidator(sources=[doc_1, doc_2])
        ev = {"source_id": "PMUY_2016", "id": "ev-pmuy"}

        res = validator.validate(ev, reference_date="2025-06-01")
        assert res.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

    def test_missing_superseded_source_id_handled_gracefully(self):
        """Doc specifies supersedes_source_id pointing to an ID not in the catalogue."""
        doc = _make_source("DOC_NEW", effective_date=date(2024, 1, 1), supersedes_source_id="UNKNOWN_OLD_DOC")
        validator = TemporalValidator(sources=[doc])

        assert "UNKNOWN_OLD_DOC" in validator.version_graph.missing_superseded_ids

        ev = {"source_id": "DOC_NEW", "id": "ev-new"}
        res = validator.validate(ev, reference_date="2024-06-01")
        assert res.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

    def test_circular_supersession_raises_error(self):
        """Doc A supersedes Doc B, and Doc B supersedes Doc A."""
        doc_a = _make_source("DOC_A", supersedes_source_id="DOC_B")
        doc_b = _make_source("DOC_B", supersedes_source_id="DOC_A")

        with pytest.raises(CircularSupersessionError, match="Circular supersession"):
            TemporalValidator(sources=[doc_a, doc_b])


class TestAmendmentsAndPartialModifications:
    def test_partial_amendment_with_unknown_provision_returns_undetermined(self):
        """
        An active amendment exists for the guidelines, but without clause mapping,
        the passage applicability cannot be definitively confirmed.
        """
        base_doc = _make_source(
            "PMAY_GUIDELINES",
            scheme="PMAY-U",
            title="PMAY-U Operational Guidelines",
            effective_date=date(2021, 1, 1),
        )
        amend_doc = _make_source(
            "PMAY_AMEND_2023",
            scheme="PMAY-U",
            title="Amendments in PMAY-U guidelines",
            effective_date=date(2023, 5, 31),
            doc_type="pdf",
        )
        validator = TemporalValidator(sources=[base_doc, amend_doc])

        ev = {"source_id": "PMAY_GUIDELINES", "id": "ev-pmay"}

        # Reference date after amendment, no provision specified -> UNDETERMINED
        res = validator.validate(ev, reference_date="2024-01-01", provision_id=None)
        assert res.temporal_status == TemporalStatus.TEMPORAL_UNDETERMINED
        assert "subject to subsequent amendment" in res.explanation
        assert "PMAY_AMEND_2023" in res.related_source_ids

        # Reference date before amendment took effect -> VALID_AT_REFERENCE_DATE
        res_early = validator.validate(ev, reference_date="2022-01-01")
        assert res_early.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

    def test_resolve_source_version_info(self):
        base_doc = _make_source("SCHEME_BASE", scheme="TEST_SCHEME", title="Scheme Guidelines", effective_date=date(2020, 1, 1))
        amend_doc = _make_source("SCHEME_AMEND", scheme="TEST_SCHEME", title="Scheme Amendment", effective_date=date(2022, 1, 1))
        validator = TemporalValidator(sources=[base_doc, amend_doc])

        vinfo = validator.resolve_source_version("SCHEME_BASE")
        assert vinfo.source_id == "SCHEME_BASE"
        assert vinfo.amendments == ["SCHEME_AMEND"]
        assert vinfo.is_amendment is False

        vinfo_amend = validator.resolve_source_version("SCHEME_AMEND")
        assert vinfo_amend.is_amendment is True


class TestReferenceDateHandling:
    def test_missing_reference_date_and_claim_without_date_returns_undetermined(self):
        src = _make_source("SRC_1", effective_date=date(2020, 1, 1))
        validator = TemporalValidator(sources=[src])

        ev = {"source_id": "SRC_1", "id": "ev-1"}
        res = validator.validate(ev, reference_date=None, claim="Beneficiaries receive financial support.")

        assert res.temporal_status == TemporalStatus.TEMPORAL_UNDETERMINED
        assert "No reference date was provided" in res.explanation

    def test_extract_reference_date_from_claim(self):
        src = _make_source("SRC_1", effective_date=date(2020, 1, 1))
        validator = TemporalValidator(sources=[src])

        ev = {"source_id": "SRC_1", "id": "ev-1"}
        claim = "Under the scheme in 2021, farmers receive support."
        res = validator.validate(ev, reference_date=None, claim=claim)

        # Extracted 2021-01-01 from claim
        assert res.reference_date == "2021-01-01"
        assert res.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

    def test_explicit_historical_reference_date(self):
        """Evaluating an answer asserting rules as of 2019 against 2020 guidelines."""
        src_2020 = _make_source("PMK_2020", effective_date=date(2020, 3, 29))
        validator = TemporalValidator(sources=[src_2020])

        ev = {"source_id": "PMK_2020", "id": "ev-2020"}
        res = validator.validate(ev, reference_date="2019-06-01")

        assert res.temporal_status == TemporalStatus.NOT_YET_EFFECTIVE


class TestProvenancePreservationAndIntegration:
    def test_preserves_ranked_evidence_provenance(self):
        src = _make_source("PMK_2020_GUIDELINES", effective_date=date(2020, 3, 29), published_date=date(2020, 3, 29))
        validator = TemporalValidator(sources=[src])

        claim = Claim(id="claim-1", text="Farmers receive ₹6,000.", source_answer_id="ans-1")
        evidence = RankedEvidence(
            claim_id="claim-1",
            evidence_id="ev-101",
            chunk_id="chk-201",
            rank=1,
            ranking_score=0.94,
            relationship=MatchRelationship.SUPPORTS,
            similarity_score=0.88,
            confidence=0.95,
            source_id="PMK_2020_GUIDELINES",
            scheme="PM-KISAN",
            doc_title="PM-KISAN Guidelines",
            published_date="2020-03-29",
            effective_date="2020-03-29",
            version_label="Revised 29-03-2020",
            evidence_text="Guidelines text...",
            metadata={"department": "Agriculture"},
        )

        res = validator.validate(evidence=evidence, reference_date="2022-01-01", claim=claim)
        assert res.claim_id == "claim-1"
        assert res.evidence_id == "ev-101"
        assert res.source_id == "PMK_2020_GUIDELINES"
        assert res.metadata["rank"] == 1
        assert res.metadata["ranking_score"] == 0.94
        assert res.metadata["chunk_id"] == "chk-201"
        assert res.metadata["department"] == "Agriculture"

    def test_preserves_claim_evidence_match_provenance(self):
        src = _make_source("SRC_MATCH", effective_date=date(2021, 1, 1))
        validator = TemporalValidator(sources=[src])

        match = ClaimEvidenceMatch(
            match_id="m-1",
            claim_id="c-1",
            evidence_id="e-1",
            chunk_id="k-1",
            claim_text="Claim text",
            evidence_text="Evidence text",
            relationship=MatchRelationship.SUPPORTS,
            confidence=0.9,
            rationale="Exact match",
            source_id="SRC_MATCH",
            scheme="SCHEME_M",
        )
        res = validator.validate(evidence=match, reference_date="2023-01-01")
        assert res.evidence_id == "e-1"
        assert res.source_id == "SRC_MATCH"
        assert res.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE


class TestBatchAndSingletonAPIs:
    def test_validate_temporal_batch_preserves_order(self):
        src = _make_source("SRC_A", effective_date=date(2020, 1, 1))
        validator = TemporalValidator(sources=[src])

        items = [
            {"id": "ev-0", "source_id": "SRC_A"},
            {"id": "ev-1", "source_id": "SRC_A"},
            {"id": "ev-2", "source_id": "SRC_A"},
        ]
        results = validator.validate_batch(items, reference_date="2022-01-01")
        assert len(results) == 3
        assert [r.evidence_id for r in results] == ["ev-0", "ev-1", "ev-2"]

    def test_singleton_get_temporal_validator(self):
        v1 = get_temporal_validator(reset=True)
        v2 = get_temporal_validator()
        assert v1 is v2

    def test_functional_apis(self):
        src = _make_source("SRC_FUNC", effective_date=date(2021, 1, 1))
        validator = TemporalValidator(sources=[src])

        res = validate_temporal(
            evidence={"id": "ev-f", "source_id": "SRC_FUNC"},
            reference_date="2022-01-01",
            validator=validator,
        )
        assert res.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

        info = resolve_source_version("SRC_FUNC", validator=validator)
        assert info.source_id == "SRC_FUNC"


class TestStep931TemporalLineageAndEligibilityAudits:
    """
    Step 9.3.1 Regression Tests for Temporal Applicability and Policy Lineage:
    - Separate mission phases (PMAY-U 1.0 vs PMAY-U 2.0)
    - Historical reference dates
    - Explicit full-document supersession vs non-superseding revisions
    - Partial amendments and timeline boundaries
    - Missing temporal applicability handling
    - Newer publications without automatic supersession
    - PM-KISAN historical vs current eligibility rules
    """

    def test_separate_mission_phases_no_automatic_supersession(self):
        """PMAY-U 1.0 and PMAY-U 2.0 represent distinct phases; 2.0 does not supersede 1.0."""
        sources = [
            _make_source(
                source_id="PMAYU_1",
                scheme="PM Awas Yojana Urban",
                published_date=date(2021, 1, 1),
                effective_date=date(2021, 1, 1),
                title="PMAY-U 1.0 Guidelines",
            ),
            _make_source(
                source_id="PMAYU_2",
                scheme="PM Awas Yojana Urban",
                published_date=date(2024, 9, 1),
                effective_date=date(2024, 9, 1),
                title="PMAY-U 2.0 Guidelines",
                supersedes_source_id=None,  # Distinct mission phase; no supersession
            ),
        ]
        validator = TemporalValidator(sources=sources)

        # At reference date 2022-01-01 (PMAY-U 1.0 era)
        res_1 = validator.validate(
            evidence={"id": "ev-1", "source_id": "PMAYU_1"},
            reference_date="2022-01-01",
        )
        assert res_1.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

        # PMAY-U 2.0 was not yet effective in 2022
        res_2 = validator.validate(
            evidence={"id": "ev-2", "source_id": "PMAYU_2"},
            reference_date="2022-01-01",
        )
        assert res_2.temporal_status == TemporalStatus.NOT_YET_EFFECTIVE

    def test_historical_reference_dates(self):
        """A historical document is valid when evaluated against a historical reference date."""
        sources = [
            _make_source(
                source_id="HIST_DOC",
                scheme="PM-KISAN",
                published_date=date(2019, 2, 1),
                effective_date=date(2019, 2, 1),
            ),
        ]
        validator = TemporalValidator(sources=sources)
        res = validator.validate(
            evidence={"id": "ev-h", "source_id": "HIST_DOC"},
            reference_date="2019-06-01",
        )
        assert res.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

    def test_explicit_full_document_supersession(self):
        """Explicit supersession replaces the older document only on/after the replacement date."""
        sources = [
            _make_source(
                source_id="DOC_OLD",
                scheme="TEST",
                published_date=date(2018, 1, 1),
                effective_date=date(2018, 1, 1),
            ),
            _make_source(
                source_id="DOC_NEW",
                scheme="TEST",
                published_date=date(2022, 1, 1),
                effective_date=date(2022, 1, 1),
                supersedes_source_id="DOC_OLD",
            ),
        ]
        validator = TemporalValidator(sources=sources)

        # Before supersession: old document is valid
        res_before = validator.validate(
            evidence={"id": "ev-o1", "source_id": "DOC_OLD"},
            reference_date="2020-01-01",
        )
        assert res_before.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

        # After supersession: old document is superseded
        res_after = validator.validate(
            evidence={"id": "ev-o2", "source_id": "DOC_OLD"},
            reference_date="2023-01-01",
        )
        assert res_after.temporal_status == TemporalStatus.SUPERSEDED
        assert "DOC_NEW" in res_after.related_source_ids

    def test_partial_amendments_boundary_and_base_association(self):
        """Amendments only bind to preceding base documents and take effect on/after their date."""
        sources = [
            _make_source(
                source_id="BASE_2021",
                scheme="PMAY-U",
                published_date=date(2021, 1, 1),
                effective_date=date(2021, 1, 1),
                title="PMAY-U Guidelines",
            ),
            _make_source(
                source_id="AMEND_2023",
                scheme="PMAY-U",
                published_date=date(2023, 5, 31),
                effective_date=date(2023, 5, 31),
                title="Amendments in PMAY-U guidelines",
            ),
            _make_source(
                source_id="PHASE_2024",
                scheme="PMAY-U",
                published_date=date(2024, 9, 1),
                effective_date=date(2024, 9, 1),
                title="PMAY-U 2.0 Guidelines",
            ),
        ]
        validator = TemporalValidator(sources=sources)

        # Verify AMEND_2023 associated with BASE_2021, NOT PHASE_2024
        info_2021 = validator.version_graph.resolve_version_info("BASE_2021")
        assert "AMEND_2023" in info_2021.amendments

        info_2024 = validator.version_graph.resolve_version_info("PHASE_2024")
        assert "AMEND_2023" not in info_2024.amendments

        # Prior to amendment date (2022-01-01), BASE_2021 is valid without amendment ambiguity
        res_pre = validator.validate(
            evidence={"id": "ev-p", "source_id": "BASE_2021"},
            reference_date="2022-01-01",
        )
        assert res_pre.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

        # After amendment date (2024-01-01), provision-unknown check returns TEMPORAL_UNDETERMINED
        res_post = validator.validate(
            evidence={"id": "ev-post", "source_id": "BASE_2021"},
            reference_date="2024-01-01",
        )
        assert res_post.temporal_status == TemporalStatus.TEMPORAL_UNDETERMINED

    def test_missing_temporal_applicability(self):
        """When dates are absent, temporal validity is determined undetermined without fabrication."""
        sources = [
            _make_source(
                source_id="NODATE_DOC",
                scheme="TEST",
                published_date=None,
                effective_date=None,
            ),
        ]
        validator = TemporalValidator(sources=sources)
        res = validator.validate(
            evidence={"id": "ev-nd", "source_id": "NODATE_DOC"},
            reference_date="2024-01-01",
        )
        assert res.temporal_status == TemporalStatus.TEMPORAL_UNDETERMINED
        assert "lacks both effective date and publication date" in res.explanation

    def test_newer_publication_does_not_automatically_supersede(self):
        """Two documents in the same scheme without supersession link remain independently valid."""
        sources = [
            _make_source(
                source_id="SCHEME_POLICY_A",
                scheme="SCHEME_X",
                published_date=date(2020, 1, 1),
                effective_date=date(2020, 1, 1),
            ),
            _make_source(
                source_id="SCHEME_POLICY_B",
                scheme="SCHEME_X",
                published_date=date(2023, 1, 1),
                effective_date=date(2023, 1, 1),
                supersedes_source_id=None,
            ),
        ]
        validator = TemporalValidator(sources=sources)
        res_a = validator.validate(
            evidence={"id": "ev-a", "source_id": "SCHEME_POLICY_A"},
            reference_date="2024-01-01",
        )
        res_b = validator.validate(
            evidence={"id": "ev-b", "source_id": "SCHEME_POLICY_B"},
            reference_date="2024-01-01",
        )
        assert res_a.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE
        assert res_b.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

    def test_pm_kisan_historical_vs_current_eligibility_scenarios(self):
        """At 2024-01-01 reference date, PM-KISAN revised 2020 guidelines are valid and active."""
        validator = TemporalValidator()  # Uses data/sources.csv
        # PM-KISAN revised operational guidelines (2020-03-29)
        res_2020 = validator.validate(
            evidence={"id": "ev-pmk20", "source_id": "PMK_2020_GUIDELINES"},
            reference_date="2024-01-01",
        )
        assert res_2020.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

        # PMK 2026 continuation announcement (effective 2026-04-01) is not yet effective at 2024-01-01
        res_2026 = validator.validate(
            evidence={"id": "ev-pmk26", "source_id": "PMK_CABINET_2026"},
            reference_date="2024-01-01",
        )
        assert res_2026.temporal_status == TemporalStatus.NOT_YET_EFFECTIVE

    def test_structural_scheme_architecture_unaffected_by_operational_amendments(self):
        """Core structural scheme architecture (verticals/pillars) remains valid despite operational amendments."""
        validator = TemporalValidator()  # Uses data/sources.csv
        # PMAY-U 2021 Guidelines has PMAYU_AMENDMENT_2023 amendment
        # For a structural claim about the four verticals:
        res = validator.validate(
            evidence={
                "id": "ev-pmayu-vert",
                "source_id": "PMAYU_2021_GUIDELINES",
                "text": "The Housing for All (Urban) Mission consists of four distinct verticals: In-situ Slum Redevelopment, CLSS, AHP, and BLC.",
            },
            claim="The Housing for All (Urban) Mission under PMAY-U consists of four distinct verticals.",
            reference_date="2024-01-01",
        )
        # Should NOT be TEMPORAL_UNDETERMINED
        assert res.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

    def test_structural_architecture_reaffirmed_by_subsequent_phase(self):
        """Subsequent phase guidelines (PMAY-U 2.0) reaffirming foundational verticals are valid at earlier reference dates."""
        validator = TemporalValidator()
        res = validator.validate(
            evidence={
                "id": "ev-pmayu2-vert",
                "source_id": "PMAYU_2024_GUIDELINES",
                "text": "PMAY-U 2.0 continues the structural verticals including Affordable Housing in Partnership and Beneficiary-led construction.",
            },
            claim="The four distinct verticals of the Housing for All (Urban) Mission under PMAY-U are: Affordable Housing in Partnership",
            reference_date="2022-01-01",
        )
        assert res.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

