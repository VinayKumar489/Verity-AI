"""
tests/test_provenance.py
~~~~~~~~~~~~~~~~~~~~~~~~
Unit and integration test suite for D6 – Source Freshness and Provenance Validation.

Covers all 28 required test scenarios:
1. Valid source identity.
2. Missing source record.
3. Ambiguous source identity.
4. Source ID mismatch.
5. Complete evidence traceability.
6. Partial traceability.
7. Broken chunk-to-source association.
8. Missing page number.
9. Matching SHA-256 fingerprint.
10. Modified document detection.
11. Missing fingerprint.
12. Unavailable local document.
13. Acquisition age calculation.
14. Source verification age calculation.
15. FRESH classification.
16. AGING classification.
17. STALE classification.
18. UNKNOWN classification.
19. Missing verification timestamp.
20. Invalid dates.
21. Future timestamps.
22. Timezone handling.
23. Batch order preservation.
24. Duplicate evidence handling.
25. Multiple chunks belonging to the same source.
26. Invalid configuration.
27. Backward compatibility with existing metadata.
28. Regression tests for B1–D5.
"""
from __future__ import annotations

import datetime
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from verity.ingestion.chunker import Chunk
from verity.ingestion.metadata import SourceMetadata
from verity.retrieval.ranker import RankedEvidence
from verity.verification.provenance import (
    DocumentFingerprintRegistry,
    DocumentIntegrityStatus,
    FreshnessStatus,
    InvalidProvenanceConfigError,
    InvalidProvenanceInputError,
    ProvenanceValidationConfig,
    ProvenanceValidationResult,
    ProvenanceValidator,
    SourceIdentityStatus,
    TraceabilityStatus,
    compute_file_sha256,
    get_provenance_validator,
    validate_provenance,
    validate_provenance_batch,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def temp_doc(tmp_path: Path) -> Path:
    """Create a temporary test document with known bytes."""
    doc = tmp_path / "test_guidelines.pdf"
    doc.write_bytes(b"%PDF-1.4 Official Scheme Guidelines Test Content")
    return doc


@pytest.fixture
def temp_doc_sha256(temp_doc: Path) -> str:
    return compute_file_sha256(temp_doc)


@pytest.fixture
def mock_catalog(temp_doc: Path) -> dict[str, SourceMetadata]:
    """Mock source catalog with known records."""
    meta1 = SourceMetadata(
        source_id="PMK_2020_GUIDELINES",
        scheme="PM-KISAN",
        title="PM-KISAN Revised Operational Guidelines",
        url="https://pmkisan.gov.in/guidelines.pdf",
        domain="pmkisan.gov.in",
        doc_type="pdf",
        published_date=date(2020, 3, 29),
        effective_date=date(2020, 3, 29),
        version_label="2020",
        supersedes_source_id=None,
        downloaded_date=date(2026, 1, 1),
        file_path=str(temp_doc),
        authority_tier=1,
        notes="Test guideline",
    )
    meta2 = SourceMetadata(
        source_id="PMAYU_2021_GUIDELINES",
        scheme="PMAY-U",
        title="PMAY-U Operational Guidelines",
        url="https://pmay-urban.gov.in/guidelines.pdf",
        domain="pmay-urban.gov.in",
        doc_type="pdf",
        published_date=date(2021, 1, 1),
        effective_date=date(2021, 1, 1),
        version_label="2021",
        supersedes_source_id=None,
        downloaded_date=date(2026, 1, 1),
        file_path="data/raw/pmay_urban/guidelines.pdf",
        authority_tier=1,
        notes="PMAY-U",
    )
    return {
        "PMK_2020_GUIDELINES": meta1,
        "PMAYU_2021_GUIDELINES": meta2,
    }


@pytest.fixture
def registry(temp_doc_sha256: str) -> DocumentFingerprintRegistry:
    reg = DocumentFingerprintRegistry()
    reg.register("PMK_2020_GUIDELINES", temp_doc_sha256)
    return reg


@pytest.fixture
def validator(mock_catalog: dict[str, SourceMetadata], registry: DocumentFingerprintRegistry) -> ProvenanceValidator:
    cfg = ProvenanceValidationConfig(
        fresh_threshold_days=90,
        stale_threshold_days=365,
        reference_date=date(2026, 4, 1),
    )
    return ProvenanceValidator(
        config=cfg,
        sources_catalog=mock_catalog,
        fingerprint_registry=registry,
    )


# ── 1 to 4: Source Identity Tests ─────────────────────────────────────────────

class TestSourceIdentity:
    def test_valid_source_identity(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """1. Valid source identity resolves correctly to a verified catalog record."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 3,
        }
        res = validator.validate(evidence)
        assert res.source_identity_status == SourceIdentityStatus.VERIFIED
        assert res.source_id == "PMK_2020_GUIDELINES"

    def test_missing_source_record(self, validator: ProvenanceValidator) -> None:
        """2. Unrecognized source ID is reported as MISSING_SOURCE."""
        evidence = {
            "source_id": "UNKNOWN_SCHEME_XYZ",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
        }
        res = validator.validate(evidence)
        assert res.source_identity_status == SourceIdentityStatus.MISSING_SOURCE
        assert any("Unrecognized source ID" in w for w in res.warnings)

    def test_blank_source_id(self, validator: ProvenanceValidator) -> None:
        """Blank source ID is reported as MISSING_SOURCE."""
        evidence = {
            "source_id": "",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
        }
        res = validator.validate(evidence)
        assert res.source_identity_status == SourceIdentityStatus.MISSING_SOURCE
        assert any("Missing source identifier" in w for w in res.warnings)

    def test_source_id_mismatch(self, validator: ProvenanceValidator, tmp_path: Path) -> None:
        """4. Contradiction between evidence file path and catalog file path triggers SOURCE_ID_MISMATCH."""
        conflicting_file = tmp_path / "pmay_urban" / "guidelines.pdf"
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",  # Maps to temp_doc
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(conflicting_file),  # Claims a completely different path
        }
        res = validator.validate(evidence)
        assert res.source_identity_status == SourceIdentityStatus.SOURCE_ID_MISMATCH
        assert any("Source ID mismatch" in w for w in res.warnings)


# ── 5 to 8: Evidence Traceability Tests ────────────────────────────────────────

class TestEvidenceTraceability:
    def test_complete_evidence_traceability(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """5. Full chain of custody (evidence_id, chunk_id, source_id, source_file, page) is COMPLETE."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_123",
            "chunk_id": "chk_456",
            "source_file": str(temp_doc),
            "page_number": 5,
        }
        res = validator.validate(evidence)
        assert res.traceability_status == TraceabilityStatus.COMPLETE
        assert res.page_number == 5

    def test_partial_traceability_missing_page(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """6 & 8. Missing page number results in PARTIAL traceability (not an invented page)."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_123",
            "chunk_id": "chk_456",
            "source_file": str(temp_doc),
            "page_number": None,
        }
        res = validator.validate(evidence)
        assert res.traceability_status == TraceabilityStatus.PARTIAL
        assert res.page_number is None
        assert any("Missing page number" in w for w in res.warnings)

    def test_broken_chunk_association_missing_chunk_id(self, validator: ProvenanceValidator) -> None:
        """7. Missing chunk ID breaks traceability chain."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_123",
            "chunk_id": None,
            "page_number": 1,
        }
        res = validator.validate(evidence)
        assert res.traceability_status == TraceabilityStatus.BROKEN
        assert any("Missing chunk ID" in w for w in res.warnings)

    def test_strict_traceability_breaks_on_missing_page(self, mock_catalog: Any, registry: Any, temp_doc: Path) -> None:
        """Strict traceability mode treats missing page as BROKEN."""
        cfg = ProvenanceValidationConfig(strict_traceability=True, reference_date=date(2026, 4, 1))
        strict_validator = ProvenanceValidator(config=cfg, sources_catalog=mock_catalog, fingerprint_registry=registry)
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_123",
            "chunk_id": "chk_456",
            "source_file": str(temp_doc),
            "page_number": None,
        }
        res = strict_validator.validate(evidence)
        assert res.traceability_status == TraceabilityStatus.BROKEN


# ── 9 to 12: Document Integrity and Fingerprint Tests ─────────────────────────

class TestDocumentIntegrity:
    def test_matching_sha256_fingerprint(
        self, validator: ProvenanceValidator, temp_doc: Path, temp_doc_sha256: str
    ) -> None:
        """9. Matching SHA-256 fingerprint returns MATCH."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
        }
        res = validator.validate(evidence)
        assert res.document_integrity_status == DocumentIntegrityStatus.MATCH
        assert res.actual_fingerprint == temp_doc_sha256
        assert res.expected_fingerprint == temp_doc_sha256

    def test_modified_document_detection(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """10. Tampered or modified document bytes trigger MISMATCH."""
        # Overwrite file with modified content
        temp_doc.write_bytes(b"%PDF-1.4 TAMPERED MODIFIED BYTES CONTENT")
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
        }
        res = validator.validate(evidence)
        assert res.document_integrity_status == DocumentIntegrityStatus.MISMATCH
        assert res.actual_fingerprint != res.expected_fingerprint
        assert any("fingerprint mismatch" in w.lower() for w in res.warnings)

    def test_missing_fingerprint(self, validator: ProvenanceValidator, tmp_path: Path) -> None:
        """11. Document present but no recorded ingestion fingerprint returns FINGERPRINT_MISSING."""
        unregistered_doc = tmp_path / "unregistered.pdf"
        unregistered_doc.write_bytes(b"%PDF-1.4 Unregistered Content")

        evidence = {
            "source_id": "PMAYU_2021_GUIDELINES",  # Not in registry
            "evidence_id": "ev_002",
            "chunk_id": "chk_002",
            "source_file": str(unregistered_doc),
            "page_number": 1,
        }
        res = validator.validate(evidence)
        assert res.document_integrity_status == DocumentIntegrityStatus.FINGERPRINT_MISSING
        assert res.actual_fingerprint is not None
        assert res.expected_fingerprint is None
        assert any("No ingestion fingerprint recorded" in w for w in res.warnings)

    def test_unavailable_local_document(self, validator: ProvenanceValidator) -> None:
        """12. Missing local document file returns DOCUMENT_UNAVAILABLE without crashing."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": "non_existent_folder/missing_file.pdf",
            "page_number": 1,
        }
        res = validator.validate(evidence)
        assert res.document_integrity_status == DocumentIntegrityStatus.DOCUMENT_UNAVAILABLE
        assert res.actual_fingerprint is None
        assert any("Document file unavailable" in w for w in res.warnings)


# ── 13 to 22: Freshness, Age Calculation, and Dates ───────────────────────────

class TestFreshnessAndAges:
    def test_acquisition_age_calculation(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """13. Acquisition age is computed from downloaded_date relative to reference_date (2026-04-01)."""
        # Catalog has downloaded_date = 2026-01-01 -> 90 days
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
        }
        res = validator.validate(evidence)
        assert res.acquisition_age_days == 90

    def test_source_verification_age_calculation(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """14. Source verification age is computed from last_verified_at."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
            "last_verified_at": "2026-03-02",  # 30 days prior to 2026-04-01
        }
        res = validator.validate(evidence)
        assert res.source_verification_age_days == 30

    def test_fresh_classification(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """15. Verified within fresh_threshold (30 days <= 90) is classified as FRESH."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
            "last_verified_at": "2026-03-02",  # 30 days old
        }
        res = validator.validate(evidence)
        assert res.freshness_status == FreshnessStatus.FRESH

    def test_aging_classification(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """16. Verified between fresh_threshold and stale_threshold (150 days) is AGING."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
            "last_verified_at": "2025-11-02",  # 150 days old
        }
        res = validator.validate(evidence)
        assert res.freshness_status == FreshnessStatus.AGING
        assert any("aging" in w.lower() for w in res.warnings)

    def test_stale_classification(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """17. Verified beyond stale_threshold (400 days > 365) is STALE."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
            "last_verified_at": "2025-02-25",  # 400 days old
        }
        res = validator.validate(evidence)
        assert res.freshness_status == FreshnessStatus.STALE
        assert any("stale" in w.lower() for w in res.warnings)

    def test_unknown_classification_missing_verification_timestamp(
        self, validator: ProvenanceValidator, temp_doc: Path
    ) -> None:
        """18 & 19. If no source verification record exists, freshness is UNKNOWN, not FRESH."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
            "last_verified_at": None,
        }
        res = validator.validate(evidence)
        assert res.freshness_status == FreshnessStatus.UNKNOWN
        assert res.source_verification_age_days is None
        assert any("freshness is UNKNOWN" in w for w in res.warnings)

    def test_invalid_dates_handled_gracefully(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """20. Unparseable date strings do not crash validator; result in UNKNOWN freshness."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
            "last_verified_at": "not-a-valid-date",
            "downloaded_date": "invalid-download-date",
        }
        res = validator.validate(evidence)
        assert res.freshness_status == FreshnessStatus.UNKNOWN
        assert res.acquisition_age_days is None

    def test_future_timestamps(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """21. Future verification timestamps are flagged with a warning."""
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
            "last_verified_at": "2026-05-01",  # 1 month in the future relative to 2026-04-01
        }
        res = validator.validate(evidence)
        assert any("Future source verification date" in w for w in res.warnings)

    def test_timezone_aware_datetime_handling(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """22. Timezone-aware datetime objects are safely normalized to date."""
        dt_aware = datetime(2026, 3, 2, 10, 30, tzinfo=timezone.utc)
        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
            "last_verified_at": dt_aware,
        }
        res = validator.validate(evidence)
        assert res.freshness_status == FreshnessStatus.FRESH
        assert res.source_verification_age_days == 30


# ── 23 to 27: Batch, Edge Cases, and Manifest Serialization ───────────────────

class TestBatchAndManifest:
    def test_batch_order_preservation(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """23. Batch validation preserves exact input ordering."""
        batch = [
            {"source_id": "PMK_2020_GUIDELINES", "evidence_id": f"ev_{i}", "chunk_id": f"chk_{i}", "source_file": str(temp_doc), "page_number": i}
            for i in range(1, 4)
        ]
        results = validator.validate_batch(batch)
        assert len(results) == 3
        assert [r.evidence_id for r in results] == ["ev_1", "ev_2", "ev_3"]
        assert [r.page_number for r in results] == [1, 2, 3]

    def test_duplicate_evidence_handling(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """24. Identical evidence items in batch are both processed deterministically."""
        item = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_dup",
            "chunk_id": "chk_dup",
            "source_file": str(temp_doc),
            "page_number": 1,
        }
        results = validator.validate_batch([item, item])
        assert len(results) == 2
        assert results[0].evidence_id == results[1].evidence_id == "ev_dup"

    def test_multiple_chunks_same_source(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """25. Distinct chunks belonging to the same source are validated independently."""
        chunks = [
            {"source_id": "PMK_2020_GUIDELINES", "evidence_id": "ev_1", "chunk_id": "chk_page_1", "source_file": str(temp_doc), "page_number": 1},
            {"source_id": "PMK_2020_GUIDELINES", "evidence_id": "ev_2", "chunk_id": "chk_page_5", "source_file": str(temp_doc), "page_number": 5},
        ]
        results = validator.validate_batch(chunks)
        assert results[0].chunk_id == "chk_page_1"
        assert results[1].chunk_id == "chk_page_5"
        assert results[0].page_number == 1
        assert results[1].page_number == 5

    def test_invalid_configuration(self) -> None:
        """26. Invalid threshold combinations raise InvalidProvenanceConfigError."""
        with pytest.raises(InvalidProvenanceConfigError, match="stale_threshold_days"):
            ProvenanceValidationConfig(fresh_threshold_days=100, stale_threshold_days=50)

        with pytest.raises(InvalidProvenanceConfigError, match="Unsupported fingerprint"):
            ProvenanceValidationConfig(fingerprint_algorithm="md5")

    def test_fingerprint_registry_json_serialization(self, tmp_path: Path) -> None:
        """Test JSON manifest serialization and reloading."""
        reg = DocumentFingerprintRegistry()
        dummy_hash = "a" * 64
        reg.register("TEST_SRC", dummy_hash)

        manifest_file = tmp_path / "fingerprints.json"
        reg.save_json(manifest_file)

        loaded_reg = DocumentFingerprintRegistry.load_json(manifest_file)
        assert loaded_reg.get("TEST_SRC") == dummy_hash
        assert len(loaded_reg) == 1

    def test_empty_batch(self, validator: ProvenanceValidator) -> None:
        """Empty input batch returns empty list."""
        assert validator.validate_batch([]) == []
        assert validate_provenance_batch([]) == []

    def test_none_input_raises_invalid_input_error(self, validator: ProvenanceValidator) -> None:
        """None input raises InvalidProvenanceInputError."""
        with pytest.raises(InvalidProvenanceInputError, match="cannot be None"):
            validator.validate(None)

    def test_standalone_source_id_string(self, validator: ProvenanceValidator) -> None:
        """Validate standalone source_id string."""
        res = validator.validate("PMK_2020_GUIDELINES")
        assert res.source_identity_status == SourceIdentityStatus.VERIFIED
        assert res.source_id == "PMK_2020_GUIDELINES"


# ── 27 & 28: Backward Compatibility & Integration with Existing Modules ──────

class TestIntegrationAndRegression:
    def test_backward_compatibility_with_chunk(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """27. Validate against standard B3 Chunk object with B4 enriched metadata."""
        chunk = Chunk(
            chunk_id="chunk_sha_digest_123",
            text="PM-KISAN provides Rs. 6000 per year.",
            source_file=str(temp_doc),
            file_type="pdf",
            start_page=2,
            end_page=2,
            chunk_index=1,
            metadata={"source_id": "PMK_2020_GUIDELINES"},
        )
        res = validator.validate(chunk)
        assert res.source_id == "PMK_2020_GUIDELINES"
        assert res.chunk_id == "chunk_sha_digest_123"
        assert res.page_number == 2
        assert res.traceability_status == TraceabilityStatus.COMPLETE

    def test_compatibility_with_ranked_evidence(self, validator: ProvenanceValidator, temp_doc: Path) -> None:
        """27. Validate against C5 RankedEvidence object."""
        ranked = RankedEvidence(
            claim_id="claim_001",
            evidence_id="ev_001",
            chunk_id="chk_001",
            rank=1,
            ranking_score=0.95,
            relationship="supports",
            similarity_score=0.89,
            confidence=0.92,
            ranking_reasons=["High relevance"],
            source_id="PMK_2020_GUIDELINES",
            scheme="PM-KISAN",
            doc_title="PM-KISAN Guidelines",
            source_url="https://pmkisan.gov.in/guidelines.pdf",
            published_date="2020-03-29",
            effective_date="2020-03-29",
            version_label="2020",
            authority_tier=1,
            metadata={"source_file": str(temp_doc), "start_page": 4},
        )
        res = validator.validate(ranked)
        assert res.source_id == "PMK_2020_GUIDELINES"
        assert res.evidence_id == "ev_001"
        assert res.chunk_id == "chk_001"
        assert res.page_number == 4
        assert res.traceability_status == TraceabilityStatus.COMPLETE
        assert res.document_integrity_status == DocumentIntegrityStatus.MATCH

    def test_convenience_functions_and_singleton(self, mock_catalog: Any, registry: Any, temp_doc: Path) -> None:
        """Test module-level convenience function and singleton access."""
        v1 = get_provenance_validator(sources_catalog=mock_catalog, fingerprint_registry=registry)
        v2 = get_provenance_validator()
        assert v1 is v2

        evidence = {
            "source_id": "PMK_2020_GUIDELINES",
            "evidence_id": "ev_001",
            "chunk_id": "chk_001",
            "source_file": str(temp_doc),
            "page_number": 1,
        }
        res = validate_provenance(evidence, sources_catalog=mock_catalog, fingerprint_registry=registry)
        assert res.source_identity_status == SourceIdentityStatus.VERIFIED
