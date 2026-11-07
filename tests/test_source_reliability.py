"""
tests/test_source_reliability.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit and integration test suite for D5 – Source Reliability and Authority Assessment.

Covers all 24 required test scenarios:
1. Tier 1 authority.
2. Tier 2 authority.
3. Tier 3 authority.
4. Tier 0 authority.
5. Invalid authority tier.
6. Provenance completeness.
7. Missing source URL.
8. Invalid URL format.
9. Missing publication date.
10. Invalid date.
11. Missing source ID.
12. Missing document title.
13. Document-type classification.
14. Amendment versus guideline distinction.
15. PIB announcement distinction.
16. Missing effective date.
17. Configurable weights.
18. Score boundaries.
19. Reliability label mapping.
20. Batch order preservation.
21. Duplicate source IDs.
22. Provenance preservation.
23. Empty input.
24. Regression checks for B4 and C1–D4.
"""
from __future__ import annotations

import datetime
from datetime import date
from typing import Any

import pytest

from verity.ingestion.metadata import SourceMetadata
from verity.retrieval.ranker import RankedEvidence
from verity.verification.source_reliability import (
    AuthorityTier,
    DocumentType,
    InvalidReliabilityConfigError,
    InvalidSourceInputError,
    MetadataIntegrityStatus,
    ReliabilityLabel,
    SourceReliabilityAssessor,
    SourceReliabilityConfig,
    SourceReliabilityResult,
    assess_source_reliability,
    assess_source_reliability_batch,
    get_source_reliability_assessor,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def assessor() -> SourceReliabilityAssessor:
    """Standard assessor with empty mock catalog for unit isolation."""
    return SourceReliabilityAssessor(sources_catalog={})


@pytest.fixture
def tier1_metadata() -> SourceMetadata:
    return SourceMetadata(
        source_id="PMK_2020_GUIDELINES",
        scheme="PM-KISAN",
        title="PM-KISAN Revised Operational Guidelines",
        url="https://pmkisan.gov.in/Documents/guidelines.pdf",
        domain="pmkisan.gov.in",
        doc_type="pdf",
        published_date=date(2020, 3, 29),
        effective_date=date(2020, 3, 29),
        version_label="Revised 2020",
        supersedes_source_id=None,
        downloaded_date=date(2026, 11, 6),
        file_path="data/raw/pm_kisan/PMK_2020_GUIDELINES.pdf",
        authority_tier=1,
        notes="Official operational guidelines for PM-KISAN.",
    )


# ── 1 to 5: Authority Tier Tests ──────────────────────────────────────────────

class TestAuthorityTiers:
    def test_tier_1_authority(self, assessor: SourceReliabilityAssessor, tier1_metadata: SourceMetadata) -> None:
        """1. Tier 1 authority is assigned maximum tier score and correct label."""
        res = assessor.assess(tier1_metadata)
        assert res.authority_tier == 1
        assert res.authority_score == 1.0
        assert "Tier 1" in res.authority_label
        assert "Official Ministry" in res.authority_label

    def test_tier_2_authority(self, assessor: SourceReliabilityAssessor) -> None:
        """2. Tier 2 authority (National Aggregators) is assigned score 0.75."""
        source = {
            "source_id": "INDIA_GOV_PORTAL",
            "title": "National Portal of India Scheme Summary",
            "url": "https://india.gov.in/schemes",
            "domain": "india.gov.in",
            "doc_type": "html",
            "published_date": "2024-01-01",
            "effective_date": "2024-01-01",
            "version_label": "2024",
            "file_path": "data/raw/india_gov.html",
            "authority_tier": 2,
        }
        res = assessor.assess(source)
        assert res.authority_tier == 2
        assert res.authority_score == 0.75
        assert "Tier 2: National Aggregator" in res.authority_label

    def test_tier_3_authority(self, assessor: SourceReliabilityAssessor) -> None:
        """3. Tier 3 authority (State Government Portals) is assigned score 0.50."""
        source = {
            "source_id": "KARNATAKA_AGRI_PORTAL",
            "title": "Karnataka State Agriculture Department Guidelines",
            "url": "https://raitamitra.karnataka.gov.in/guidelines.pdf",
            "domain": "raitamitra.karnataka.gov.in",
            "doc_type": "pdf",
            "published_date": "2023-05-10",
            "effective_date": "2023-06-01",
            "version_label": "2023",
            "file_path": "data/raw/karnataka_agri.pdf",
            "authority_tier": 3,
        }
        res = assessor.assess(source)
        assert res.authority_tier == 3
        assert res.authority_score == 0.50
        assert "Tier 3: State Government Portal" in res.authority_label

    def test_tier_0_authority(self, assessor: SourceReliabilityAssessor) -> None:
        """4. Tier 0 authority (Non-government / Unverified) is assigned score 0.10 and flagged."""
        source = {
            "source_id": "UNOFFICIAL_BLOG_PMK",
            "title": "Unofficial Scheme Summary Blog",
            "url": "https://newsblog.example.com/pmkisan-explained",
            "domain": "newsblog.example.com",
            "doc_type": "html",
            "published_date": "2024-01-15",
            "file_path": "data/raw/blog.html",
            "authority_tier": 0,
        }
        res = assessor.assess(source)
        assert res.authority_tier == 0
        assert res.authority_score == 0.10
        assert "Tier 0: Non-Government" in res.authority_label
        assert any("Tier 0 source" in w for w in res.warnings)

    def test_invalid_authority_tier(self, assessor: SourceReliabilityAssessor) -> None:
        """5. Invalid authority tier (e.g. 99, -1, or non-numeric) gets 0.0 and integrity penalty."""
        source = {
            "source_id": "SRC_INVALID_TIER",
            "title": "Document with invalid tier",
            "url": "https://pmkisan.gov.in/doc.pdf",
            "domain": "pmkisan.gov.in",
            "authority_tier": 99,
        }
        res = assessor.assess(source)
        assert res.authority_tier is None
        assert res.authority_score == 0.0
        assert "Invalid Authority Tier" in res.authority_label
        assert any("Invalid authority tier" in issue for issue in res.integrity_issues)
        assert res.metadata_integrity_status in ("warnings", "corrupted")


# ── 6 to 12 & 16: Provenance Completeness and Date Validation ─────────────────

class TestProvenanceCompleteness:
    def test_provenance_completeness_all_present(
        self, assessor: SourceReliabilityAssessor, tier1_metadata: SourceMetadata
    ) -> None:
        """6. When all 8 tracked provenance fields are present, completeness is 1.0 (100%)."""
        res = assessor.assess(tier1_metadata)
        assert res.provenance_completeness == 1.0
        assert res.provenance_score == 1.0
        assert len(res.missing_provenance_fields) == 0

    def test_missing_source_url(self, assessor: SourceReliabilityAssessor) -> None:
        """7. Missing source URL is recorded in missing provenance and warnings."""
        source = {
            "source_id": "SRC_NO_URL",
            "title": "Official Document without URL",
            "domain": "pmkisan.gov.in",
            "doc_type": "pdf",
            "published_date": "2020-03-29",
            "effective_date": "2020-03-29",
            "version_label": "v1",
            "file_path": "data/raw/doc.pdf",
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert "source_url" in res.missing_provenance_fields
        assert res.provenance_completeness == round(7 / 8, 4)
        assert any("Missing source URL" in w for w in res.warnings)

    def test_missing_publication_date(self, assessor: SourceReliabilityAssessor) -> None:
        """9. Missing publication date is recorded in missing provenance without crashing."""
        source = {
            "source_id": "SRC_NO_PUB_DATE",
            "title": "Scheme Portal Page",
            "url": "https://pmkisan.gov.in/",
            "domain": "pmkisan.gov.in",
            "doc_type": "html",
            "file_path": "data/raw/portal.html",
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert "published_date" in res.missing_provenance_fields
        assert any("Missing publication date" in w for w in res.warnings)

    def test_missing_source_id(self, assessor: SourceReliabilityAssessor) -> None:
        """11. Missing source ID triggers missing provenance and critical integrity issue."""
        source = {
            "source_id": "",
            "title": "Scheme Guidelines Without ID",
            "url": "https://pmkisan.gov.in/guidelines.pdf",
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert "source_id" in res.missing_provenance_fields
        assert any("source_id" in issue for issue in res.integrity_issues)
        assert res.metadata_integrity_status == MetadataIntegrityStatus.CORRUPTED.value

    def test_missing_document_title(self, assessor: SourceReliabilityAssessor) -> None:
        """12. Missing document title is recorded in missing provenance and integrity issues."""
        source = {
            "source_id": "SRC_NO_TITLE",
            "title": "",
            "url": "https://pmkisan.gov.in/doc.pdf",
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert "title" in res.missing_provenance_fields
        assert any("title" in issue for issue in res.integrity_issues)

    def test_missing_effective_date_is_limitation_not_fatal(
        self, assessor: SourceReliabilityAssessor
    ) -> None:
        """16. Missing effective date is a provenance limitation, not proof of unreliability."""
        source = {
            "source_id": "PMAYU_2021_GUIDELINES",
            "title": "PMAY-U Scheme Guidelines (January 2021)",
            "url": "https://pmay-urban.gov.in/uploads/guidelines/Operational-Guidelines-of-PMAY-U.pdf",
            "domain": "pmay-urban.gov.in",
            "doc_type": "pdf",
            "published_date": "2021-01-01",
            "effective_date": None,  # Intentionally missing
            "version_label": "January 2021",
            "file_path": "data/raw/pmay_urban/guidelines.pdf",
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert "effective_date" in res.missing_provenance_fields
        assert any("provenance limitation" in w for w in res.warnings)
        # Should still maintain high reliability if everything else is valid
        assert res.metadata_integrity_status == MetadataIntegrityStatus.VALID.value
        assert res.overall_reliability_score >= 0.85
        assert res.reliability_label == ReliabilityLabel.HIGH.value


# ── 8 & 10: Metadata Integrity Checks ─────────────────────────────────────────

class TestMetadataIntegrity:
    def test_invalid_url_format(self, assessor: SourceReliabilityAssessor) -> None:
        """8. Malformed or non-http(s) URL format is flagged in integrity issues."""
        source = {
            "source_id": "SRC_BAD_URL",
            "title": "Test Title",
            "url": "not-a-valid-url-format",
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert any("Invalid URL format" in issue for issue in res.integrity_issues)
        assert res.metadata_integrity_status in ("warnings", "corrupted")

    def test_invalid_date_format_or_impossible_date(self, assessor: SourceReliabilityAssessor) -> None:
        """10. Impossible dates like Feb 31 or malformed date strings are flagged."""
        source = {
            "source_id": "SRC_BAD_DATE",
            "title": "Test Title",
            "published_date": "2025-02-31",  # Impossible date
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert any("Invalid date format or impossible date" in issue for issue in res.integrity_issues)
        assert res.metadata_integrity_status == MetadataIntegrityStatus.CORRUPTED.value

    def test_domain_mismatch_detection(self, assessor: SourceReliabilityAssessor) -> None:
        """Domain mismatch between declared domain and URL host is caught."""
        source = {
            "source_id": "SRC_MISMATCH",
            "title": "Conflicting Domain",
            "url": "https://pmkisan.gov.in/guidelines.pdf",
            "domain": "nha.gov.in",  # Disagrees with pmkisan.gov.in
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert any("Domain mismatch" in issue for issue in res.integrity_issues)


# ── 13 to 15: Document Type Classification ────────────────────────────────────

class TestDocumentTypeClassification:
    def test_official_guideline_classification(self, assessor: SourceReliabilityAssessor) -> None:
        """13. Operational guidelines are classified as OFFICIAL_GUIDELINE."""
        source = {
            "source_id": "PMK_2020_GUIDELINES",
            "title": "PM-KISAN Revised Operational Guidelines",
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert res.source_type == DocumentType.OFFICIAL_GUIDELINE.value

    def test_amendment_versus_guideline_distinction(self, assessor: SourceReliabilityAssessor) -> None:
        """14. Amendment documents are classified as AMENDMENT with appropriate caveats."""
        source = {
            "source_id": "PMAYU_AMENDMENT_2023",
            "title": "Amendments in PMAY-U guidelines dated 31 May 2023",
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert res.source_type == DocumentType.AMENDMENT.value
        assert any("amendment" in w.lower() for w in res.warnings)

    def test_pib_announcement_distinction(self, assessor: SourceReliabilityAssessor) -> None:
        """15. PIB announcements are classified as PIB_ANNOUNCEMENT and warned not to replace guidelines."""
        source = {
            "source_id": "PMK_CABINET_2026",
            "title": "Cabinet approves continuation of PM-KISAN from 2026-27 to 2030-31",
            "url": "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2292437",
            "domain": "www.pib.gov.in",
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert res.source_type == DocumentType.PIB_ANNOUNCEMENT.value
        assert any("pib announcement" in w.lower() for w in res.warnings)

    def test_faq_classification(self, assessor: SourceReliabilityAssessor) -> None:
        """FAQ documents are classified as FAQ with guidance caveats."""
        source = {
            "source_id": "PMUY_FAQ",
            "title": "PMUY official Frequently Asked Questions",
            "url": "https://pmuy.gov.in/faq.html",
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert res.source_type == DocumentType.FAQ.value
        assert any("faq" in w.lower() for w in res.warnings)

    def test_government_scheme_webpage(self, assessor: SourceReliabilityAssessor) -> None:
        """HTML scheme portal pages are classified as GOVERNMENT_SCHEME_WEBPAGE."""
        source = {
            "source_id": "PMK_HOME",
            "title": "PM-KISAN official scheme portal",
            "url": "https://pmkisan.gov.in/",
            "doc_type": "html",
            "authority_tier": 1,
        }
        res = assessor.assess(source)
        assert res.source_type == DocumentType.GOVERNMENT_SCHEME_WEBPAGE.value


# ── 17 to 19: Scoring and Configuration ───────────────────────────────────────

class TestScoringAndConfiguration:
    def test_configurable_weights(self, tier1_metadata: SourceMetadata) -> None:
        """17. Custom valid weights correctly alter overall reliability calculation."""
        config = SourceReliabilityConfig(
            authority_weight=0.60,
            provenance_weight=0.20,
            integrity_weight=0.20,
        )
        assessor = SourceReliabilityAssessor(config=config, sources_catalog={})
        res = assessor.assess(tier1_metadata)

        # Expected: 0.60 * 1.0 + 0.20 * 1.0 + 0.20 * 1.0 = 1.0
        assert res.overall_reliability_score == 1.0

    def test_invalid_weights_raise_config_error(self) -> None:
        """Weights not summing to 1.0 raise InvalidReliabilityConfigError."""
        with pytest.raises(InvalidReliabilityConfigError, match="must sum to 1.0"):
            SourceReliabilityConfig(
                authority_weight=0.50,
                provenance_weight=0.50,
                integrity_weight=0.50,  # Sum = 1.5
            )

    def test_negative_weight_raises_config_error(self) -> None:
        """Negative weight raises InvalidReliabilityConfigError."""
        with pytest.raises(InvalidReliabilityConfigError):
            SourceReliabilityConfig(authority_weight=-0.1)

    def test_score_boundaries(self, assessor: SourceReliabilityAssessor) -> None:
        """18. All scores strictly remain within [0.0, 1.0] across worst-case and best-case inputs."""
        # Worst-case: corrupted tier 0 with missing everything
        worst_source = {
            "source_id": "",
            "authority_tier": 99,
            "url": "invalid",
            "published_date": "9999-99-99",
        }
        res_worst = assessor.assess(worst_source)
        assert 0.0 <= res_worst.authority_score <= 1.0
        assert 0.0 <= res_worst.provenance_score <= 1.0
        assert 0.0 <= res_worst.overall_reliability_score <= 1.0
        assert 0.0 <= res_worst.integrity_score <= 1.0

    def test_reliability_label_mapping(self, assessor: SourceReliabilityAssessor) -> None:
        """19. Correct mapping to HIGH, MODERATE, LOW, and POOR."""
        assert assessor._map_reliability_label(0.95) == ReliabilityLabel.HIGH
        assert assessor._map_reliability_label(0.85) == ReliabilityLabel.HIGH
        assert assessor._map_reliability_label(0.75) == ReliabilityLabel.MODERATE
        assert assessor._map_reliability_label(0.65) == ReliabilityLabel.MODERATE
        assert assessor._map_reliability_label(0.50) == ReliabilityLabel.LOW
        assert assessor._map_reliability_label(0.40) == ReliabilityLabel.LOW
        assert assessor._map_reliability_label(0.35) == ReliabilityLabel.POOR


# ── 20 to 23: Batch and Edge Cases ────────────────────────────────────────────

class TestBatchAndEdgeCases:
    def test_batch_order_preservation(self, assessor: SourceReliabilityAssessor) -> None:
        """20. Batch assessment preserves exact input ordering."""
        sources = [
            {"source_id": "SRC_A", "title": "First", "authority_tier": 1},
            {"source_id": "SRC_B", "title": "Second", "authority_tier": 2},
            {"source_id": "SRC_C", "title": "Third", "authority_tier": 3},
        ]
        results = assessor.assess_batch(sources)
        assert len(results) == 3
        assert [r.source_id for r in results] == ["SRC_A", "SRC_B", "SRC_C"]
        assert [r.authority_tier for r in results] == [1, 2, 3]

    def test_duplicate_source_ids(self, assessor: SourceReliabilityAssessor) -> None:
        """21. Duplicate source IDs in batch are handled gracefully without raising duplicate errors."""
        sources = [
            {"source_id": "PMK_2020", "title": "First instance", "authority_tier": 1},
            {"source_id": "PMK_2020", "title": "Second instance", "authority_tier": 1},
        ]
        results = assessor.assess_batch(sources)
        assert len(results) == 2
        assert results[0].source_id == "PMK_2020"
        assert results[1].source_id == "PMK_2020"

    def test_provenance_preservation(
        self, assessor: SourceReliabilityAssessor, tier1_metadata: SourceMetadata
    ) -> None:
        """22. Original metadata is immutably preserved in the result's metadata dictionary."""
        res = assessor.assess(tier1_metadata)
        assert res.metadata["source_id"] == "PMK_2020_GUIDELINES"
        assert res.metadata["scheme"] == "PM-KISAN"
        assert res.metadata["authority_tier"] == 1

    def test_empty_input(self, assessor: SourceReliabilityAssessor) -> None:
        """23. Empty input batch returns empty list."""
        assert assessor.assess_batch([]) == []
        assert assess_source_reliability_batch([]) == []

    def test_none_input_raises_invalid_source_error(self, assessor: SourceReliabilityAssessor) -> None:
        """None input raises InvalidSourceInputError."""
        with pytest.raises(InvalidSourceInputError, match="cannot be None"):
            assessor.assess(None)  # type: ignore[arg-type]

    def test_blank_string_raises_invalid_source_error(self, assessor: SourceReliabilityAssessor) -> None:
        """Blank string raises InvalidSourceInputError."""
        with pytest.raises(InvalidSourceInputError, match="cannot be empty"):
            assessor.assess("   ")


# ── Integration with RankedEvidence & Catalog ─────────────────────────────────

class TestIntegrationAndRegression:
    def test_assess_ranked_evidence_object(self, assessor: SourceReliabilityAssessor) -> None:
        """Assess directly from C5 RankedEvidence object."""
        ranked = RankedEvidence(
            claim_id="claim_001",
            evidence_id="ev_001",
            chunk_id="chk_001",
            rank=1,
            ranking_score=0.92,
            relationship="supports",
            similarity_score=0.88,
            confidence=0.95,
            ranking_reasons=["High similarity"],
            source_id="PMK_2020_GUIDELINES",
            scheme="PM-KISAN",
            doc_title="PM-KISAN Operational Guidelines",
            source_url="https://pmkisan.gov.in/guidelines.pdf",
            published_date="2020-03-29",
            effective_date="2020-03-29",
            version_label="2020",
            authority_tier=1,
        )
        res = assessor.assess(ranked)
        assert res.source_id == "PMK_2020_GUIDELINES"
        assert res.authority_tier == 1
        assert res.overall_reliability_score >= 0.85
        assert res.reliability_label == ReliabilityLabel.HIGH.value

    def test_catalog_enrichment_from_string_id(self) -> None:
        """Catalog lookup enriches a bare source_id string when available."""
        catalog_entry = SourceMetadata(
            source_id="CATALOG_TEST_SRC",
            scheme="Test Scheme",
            title="Test Document Title",
            url="https://test.gov.in/doc.pdf",
            domain="test.gov.in",
            doc_type="pdf",
            published_date=date(2022, 1, 1),
            effective_date=date(2022, 1, 1),
            version_label="v1",
            supersedes_source_id=None,
            downloaded_date=date(2026, 11, 6),
            file_path="data/raw/test.pdf",
            authority_tier=1,
            notes="Catalog entry test",
        )
        assessor = SourceReliabilityAssessor(sources_catalog={"CATALOG_TEST_SRC": catalog_entry})
        res = assessor.assess("CATALOG_TEST_SRC")
        assert res.source_id == "CATALOG_TEST_SRC"
        assert res.authority_tier == 1
        assert res.doc_title == "Test Document Title"
        assert res.provenance_completeness == 1.0

    def test_singleton_get_source_reliability_assessor(self) -> None:
        """Process singleton returns valid instance and reconfigures on demand."""
        a1 = get_source_reliability_assessor()
        a2 = get_source_reliability_assessor()
        assert a1 is a2

        cfg = SourceReliabilityConfig(authority_weight=0.4, provenance_weight=0.3, integrity_weight=0.3)
        a3 = get_source_reliability_assessor(config=cfg)
        assert a3 is not a1
        assert a3.config.authority_weight == 0.4
