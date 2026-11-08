"""
Unit tests for Step 9.3.2: Corpus metadata synchronization and verification inputs.

Tests verify:
1. Exact metadata consistency between data/sources.csv and data/vector_store/chunks.json.
2. Vector store size, dimension (384), model, and 5-scheme coverage.
3. Precedence of canonical source manifest over stale chunk metadata in TemporalValidator.
4. Proper mission phase separation for PMAY-U (no spurious supersession).
5. Proper effective date propagation for CSSS and PMAY-U.
6. EvidenceResult metadata propagation from vector search hits.
7. Verification of vector store backup directory existence and completeness.
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from verity.ingestion.metadata import load_sources_csv, SourceMetadata
from verity.retrieval.vector_store import VectorStore, VectorSearchResult
from verity.retrieval.retriever import EvidenceResult
from verity.verification.temporal import TemporalValidator, TemporalStatus

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCES_CSV = PROJECT_ROOT / "data" / "sources.csv"
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"
BACKUP_DIR = PROJECT_ROOT / "data" / "vector_store_backup"


class TestCorpusMetadataSync:
    """Suite verifying corpus metadata consistency across sources.csv and chunks.json."""

    @pytest.fixture
    def sources_catalog(self) -> dict[str, SourceMetadata]:
        assert SOURCES_CSV.exists(), f"Missing {SOURCES_CSV}"
        return load_sources_csv(SOURCES_CSV)

    @pytest.fixture
    def persisted_chunks(self) -> list[dict]:
        chunks_file = VECTOR_STORE_DIR / "chunks.json"
        assert chunks_file.exists(), f"Missing {chunks_file}"
        with open(chunks_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("chunks", [])

    def test_sources_catalog_has_all_five_schemes(self, sources_catalog: dict[str, SourceMetadata]) -> None:
        schemes = {s.scheme for s in sources_catalog.values() if s.scheme}
        expected = {
            "PM-KISAN",
            "Ayushman Bharat PM-JAY",
            "PM Awas Yojana Urban",
            "PM Ujjwala Yojana",
            "National Scholarship Portal - CSSS",
        }
        assert expected.issubset(schemes), f"Missing schemes: {expected - schemes}"

    def test_chunks_json_matches_canonical_sources_metadata(
        self, sources_catalog: dict[str, SourceMetadata], persisted_chunks: list[dict]
    ) -> None:
        assert len(persisted_chunks) == 1114, f"Expected 1114 chunks, found {len(persisted_chunks)}"

        for chunk in persisted_chunks:
            meta = chunk.get("metadata", {})
            sid = meta.get("source_id")
            if not sid or sid not in sources_catalog:
                continue

            can = sources_catalog[sid]
            # Scheme match
            assert meta.get("scheme") == can.scheme, f"Scheme mismatch for {sid}"

            # Effective date match (ISO format or None)
            expected_eff = can.effective_date.isoformat() if can.effective_date else None
            assert meta.get("effective_date") == expected_eff, (
                f"Effective date mismatch for {sid}: chunk has {meta.get('effective_date')} vs {expected_eff}"
            )

            # Supersedes source ID match
            expected_sup = can.supersedes_source_id or None
            assert meta.get("supersedes_source_id") == expected_sup, (
                f"Supersedes mismatch for {sid}: chunk has {meta.get('supersedes_source_id')} vs {expected_sup}"
            )

    def test_pmayu_mission_phases_have_no_supersession_in_chunks(self, persisted_chunks: list[dict]) -> None:
        pmayu_2024_chunks = [
            c for c in persisted_chunks if c.get("metadata", {}).get("source_id") == "PMAYU_2024_GUIDELINES"
        ]
        assert len(pmayu_2024_chunks) == 452
        for c in pmayu_2024_chunks:
            assert c["metadata"].get("supersedes_source_id") is None
            assert c["metadata"].get("effective_date") == "2024-09-01"

        pmayu_2021_chunks = [
            c for c in persisted_chunks if c.get("metadata", {}).get("source_id") == "PMAYU_2021_GUIDELINES"
        ]
        assert len(pmayu_2021_chunks) == 381
        for c in pmayu_2021_chunks:
            assert c["metadata"].get("effective_date") == "2021-01-01"

    def test_csss_chunks_have_clean_lineage_and_effective_dates(self, persisted_chunks: list[dict]) -> None:
        csss_guide_chunks = [
            c for c in persisted_chunks if c.get("metadata", {}).get("source_id") == "CSSS_GUIDELINES_2019"
        ]
        assert len(csss_guide_chunks) == 21
        for c in csss_guide_chunks:
            assert c["metadata"].get("effective_date") == "2019-07-01"

        csss_faq_chunks = [
            c for c in persisted_chunks if c.get("metadata", {}).get("source_id") == "CSSS_FAQ_2025_26"
        ]
        assert len(csss_faq_chunks) == 44
        for c in csss_faq_chunks:
            assert c["metadata"].get("supersedes_source_id") is None


class TestVectorStoreIntegrity:
    """Suite verifying vector store physical files, dimension, and recovery backup."""

    def test_backup_directory_is_complete(self) -> None:
        assert BACKUP_DIR.exists(), f"Backup directory {BACKUP_DIR} should exist"
        backup_files = {f.name for f in BACKUP_DIR.iterdir()}
        required = {"build_manifest.json", "chunks.json", "faiss.index"}
        assert required.issubset(backup_files), f"Missing in backup: {required - backup_files}"

    def test_vector_store_loads_and_verifies_count_and_schemes(self) -> None:
        vs = VectorStore.from_persisted(VECTOR_STORE_DIR, dimension=384)
        assert vs.size == 1114
        assert vs.dimension == 384

        schemes = {c.metadata.get("scheme") for c in vs._chunks if c.metadata.get("scheme")}
        assert len(schemes) == 5

    def test_build_manifest_contains_expected_model_and_counts(self) -> None:
        manifest_file = VECTOR_STORE_DIR / "build_manifest.json"
        assert manifest_file.exists()
        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        assert manifest.get("embedding_model") == "intfloat/multilingual-e5-small"
        assert manifest.get("total_vectors") == 1114
        assert manifest.get("total_chunks") == 1114
        assert manifest.get("embedding_dimension") == 384


class TestMetadataPropagationIntoVerification:
    """Suite testing metadata propagation through EvidenceResult and TemporalValidator."""

    def test_evidence_result_from_search_result_propagates_all_metadata(self) -> None:
        meta = {
            "source_id": "PMAYU_2021_GUIDELINES",
            "scheme": "PM Awas Yojana Urban",
            "doc_title": "Operational Guidelines of PMAY-U",
            "source_url": "https://pmay-urban.gov.in/guidelines.pdf",
            "published_date": "2021-01-01",
            "effective_date": "2021-01-01",
            "version_label": "2021 Guidelines",
            "authority_tier": 1,
            "supersedes_source_id": None,
        }
        res = VectorSearchResult(
            chunk_id="chunk-abc-123",
            score=0.92,
            text="Beneficiary-led construction vertical provisions.",
            source_file="PMAYU_2021_GUIDELINES.pdf",
            file_type="pdf",
            start_page=5,
            end_page=6,
            chunk_index=4,
            metadata=meta,
        )

        ev = EvidenceResult.from_search_result(claim_id="claim-1", result=res)
        assert ev.source_id == "PMAYU_2021_GUIDELINES"
        assert ev.effective_date == "2021-01-01"
        assert ev.published_date == "2021-01-01"
        assert ev.authority_tier == 1
        assert ev.scheme == "PM Awas Yojana Urban"

    def test_temporal_validator_respects_canonical_catalog_over_stale_evidence(self) -> None:
        validator = TemporalValidator()

        # Simulate evidence carrying stale supersession metadata
        stale_evidence = {
            "evidence_id": "ev-test-1",
            "source_id": "PMAYU_2024_GUIDELINES",
            "metadata": {
                "source_id": "PMAYU_2024_GUIDELINES",
                "supersedes_source_id": "PMAYU_2021_GUIDELINES",  # Stale field!
                "effective_date": "2024-09-01",
            },
        }

        # Validate against reference date 2022-01-01 (when PMAY-U 2.0 is not yet effective)
        result_2022 = validator.validate(evidence=stale_evidence, reference_date="2022-01-01")
        assert result_2022.temporal_status == TemporalStatus.NOT_YET_EFFECTIVE

        # Crucially, canonical sources catalog specifies supersedes_source_id is None
        assert result_2022.supersedes_source_id is None

        # Validate PMAYU 1.0 at reference date 2022-01-01
        pma1_evidence = {
            "evidence_id": "ev-test-2",
            "source_id": "PMAYU_2021_GUIDELINES",
            "metadata": {
                "source_id": "PMAYU_2021_GUIDELINES",
                "effective_date": "2021-01-01",
            },
        }
        result_pma1 = validator.validate(evidence=pma1_evidence, reference_date="2022-01-01")
        # Must be VALID_AT_REFERENCE_DATE (not superseded)
        assert result_pma1.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE
