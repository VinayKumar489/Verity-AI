"""
tests/test_ingestion_index.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for Step 4 – Government Document Corpus Ingestion and FAISS Index Building.

Covers:
  - Manifest validation and categorization (valid, skipped, missing)
  - SHA-256 file hashing for provenance integrity
  - Document ingestion, cleaning, chunking, and enrichment
  - Safe persistence, atomic staging, and rebuild protection
  - Mocked embedding generation and FAISS vector store population
  - Build manifest JSON generation and schema validation
  - Retrieval smoke-testing and scheme filter validation
  - CLI parsing and option handling
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from scripts.build_vector_index import (
    BUILD_MANIFEST_FILENAME,
    EXPECTED_SCHEMES,
    build_corpus_index,
    calculate_file_sha256,
    ingest_documents,
    main,
    parse_args,
    run_retrieval_smoke_test,
    validate_manifest,
)
from verity.ingestion.chunker import Chunk
from verity.ingestion.embedder import EmbeddingModel, EmbeddingResult
from verity.ingestion.metadata import SourceMetadata
from verity.retrieval.retriever import EvidenceFilter, EvidenceResult, EvidenceRetriever
from verity.retrieval.vector_store import INDEX_FILENAME, METADATA_FILENAME, VectorStore


# ── Fixtures & Helpers ────────────────────────────────────────────────────────

def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    headers = [
        "source_id", "scheme", "title", "url", "domain", "doc_type",
        "published_date", "effective_date", "version_label",
        "supersedes_source_id", "downloaded_date", "file_path",
        "authority_tier", "notes",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            writer.writerow({h: r.get(h, "") for h in headers})


class MockEmbeddingModel:
    """Fast, deterministic mock for EmbeddingModel (384-d float32 vectors)."""

    def __init__(self, dimension: int = 384, model_name: str = "test-model") -> None:
        self.embedding_dim = dimension
        self.model_name = model_name
        self.batch_size = 16

    def embed_chunks(self, chunks: list[Chunk]) -> list[EmbeddingResult]:
        results: list[EmbeddingResult] = []
        for i, c in enumerate(chunks):
            # Deterministic pseudo-vector based on index
            vec = np.zeros(self.embedding_dim, dtype=np.float32)
            vec[i % self.embedding_dim] = 1.0
            results.append(EmbeddingResult(chunk=c, vector=vec))
        return results

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        vec[0] = 1.0
        return vec


# ── Tests for Manifest Validation ─────────────────────────────────────────────

def test_calculate_file_sha256(tmp_path: Path) -> None:
    test_file = tmp_path / "sample.txt"
    test_file.write_text("Verity AI Government Evidence Testing", encoding="utf-8")
    h = calculate_file_sha256(test_file)
    assert isinstance(h, str)
    assert len(h) == 64  # SHA-256 hex string


def test_validate_manifest_categorization(tmp_path: Path) -> None:
    csv_file = tmp_path / "sources.csv"
    existing_doc = tmp_path / "doc1.pdf"
    existing_doc.write_text("fake pdf content", encoding="utf-8")

    rows = [
        {
            "source_id": "SRC_VALID",
            "scheme": "PM-KISAN",
            "title": "Valid Doc",
            "file_path": str(existing_doc),
            "notes": "Official operational guidelines",
        },
        {
            "source_id": "SRC_SKIPPED",
            "scheme": "PM-KISAN",
            "title": "Skipped Doc",
            "file_path": str(tmp_path / "nonexistent_skipped.pdf"),
            "notes": "SKIPPED: URL returned blank page",
        },
        {
            "source_id": "SRC_MISSING",
            "scheme": "PM Awas Yojana Urban",
            "title": "Missing Doc",
            "file_path": str(tmp_path / "nonexistent_missing.pdf"),
            "notes": "User has not yet downloaded",
        },
    ]
    _write_csv(csv_file, rows)

    audit = validate_manifest(csv_file, project_root=tmp_path)
    assert len(audit["valid"]) == 1
    assert audit["valid"][0][0].source_id == "SRC_VALID"
    assert len(audit["skipped"]) == 1
    assert audit["skipped"][0]["source_id"] == "SRC_SKIPPED"
    assert len(audit["missing"]) == 1
    assert audit["missing"][0]["source_id"] == "SRC_MISSING"
    assert "PM-KISAN" in audit["schemes_represented"]


def test_validate_manifest_file_not_found() -> None:
    with pytest.raises(FileNotFoundError, match="Sources manifest CSV not found"):
        validate_manifest(Path("nonexistent_path/sources.csv"))


# ── Tests for Document Ingestion and Chunking ─────────────────────────────────

def test_ingest_documents_mock(tmp_path: Path) -> None:
    html_file = tmp_path / "test.html"
    html_file.write_text("<html><body><h1>Scheme Details</h1><p>Financial benefit ₹6000.</p></body></html>", encoding="utf-8")

    src = SourceMetadata(
        source_id="TEST_HTML",
        scheme="PM-KISAN",
        title="Test Scheme HTML",
        url="https://test.gov.in",
        domain="test.gov.in",
        doc_type="html",
        published_date=None,
        effective_date=None,
        version_label="v1",
        supersedes_source_id=None,
        downloaded_date=None,
        file_path=str(html_file),
        authority_tier=1,
        notes=None,
    )

    valid_entries = [(src, html_file, "mock_sha256")]
    chunks, reports = ingest_documents(valid_entries, chunk_size=200, chunk_overlap=20)

    assert len(chunks) >= 1
    assert len(reports) == 1
    assert reports[0]["source_id"] == "TEST_HTML"
    assert reports[0]["chunk_count"] == len(chunks)
    assert chunks[0].metadata["source_id"] == "TEST_HTML"
    assert chunks[0].metadata["scheme"] == "PM-KISAN"


# ── Tests for Index Building and Persistence ──────────────────────────────────

def test_build_corpus_index_mock(tmp_path: Path) -> None:
    sources_csv = tmp_path / "sources.csv"
    html_file = tmp_path / "scheme.html"
    html_file.write_text("<html><body><p>Ayushman Bharat PM-JAY ₹5 lakh cover.</p></body></html>", encoding="utf-8")
    output_dir = tmp_path / "vector_store"

    rows = [
        {
            "source_id": "PMJAY_DOC",
            "scheme": "Ayushman Bharat PM-JAY",
            "title": "AB PM-JAY Guidelines",
            "file_path": str(html_file),
            "authority_tier": "1",
            "notes": "Verified source",
        }
    ]
    _write_csv(sources_csv, rows)

    mock_embedder = MockEmbeddingModel(dimension=384)

    report = build_corpus_index(
        sources_path=sources_csv,
        output_dir=output_dir,
        rebuild=True,
        embedder=mock_embedder,
    )

    assert report["status"] == "success"
    assert report["ingested_sources"] == 1
    assert report["total_chunks"] >= 1
    assert report["total_vectors"] == report["total_chunks"]

    # Verify persistence files exist
    assert (output_dir / INDEX_FILENAME).exists()
    assert (output_dir / METADATA_FILENAME).exists()
    assert (output_dir / BUILD_MANIFEST_FILENAME).exists()

    # Verify manifest JSON content
    manifest_data = json.loads((output_dir / BUILD_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest_data["total_chunks"] == report["total_chunks"]
    assert manifest_data["embedding_dimension"] == 384
    assert len(manifest_data["sources"]) == 1

    # Verify reload
    reloaded = VectorStore.from_persisted(output_dir, dimension=384)
    assert reloaded.size == report["total_vectors"]


def test_build_corpus_index_rebuild_protection(tmp_path: Path) -> None:
    sources_csv = tmp_path / "sources.csv"
    output_dir = tmp_path / "vector_store"
    output_dir.mkdir(parents=True)
    (output_dir / INDEX_FILENAME).write_bytes(b"dummy")

    rows = [
        {"source_id": "S1", "scheme": "PM-KISAN", "file_path": "fake.pdf"}
    ]
    _write_csv(sources_csv, rows)

    with pytest.raises(FileExistsError, match="Vector store already exists"):
        build_corpus_index(
            sources_path=sources_csv,
            output_dir=output_dir,
            rebuild=False,
            validate_only=False,
        )


def test_build_corpus_index_validate_only(tmp_path: Path) -> None:
    sources_csv = tmp_path / "sources.csv"
    existing_doc = tmp_path / "doc.html"
    existing_doc.write_text("<html><body>Valid content</body></html>", encoding="utf-8")
    output_dir = tmp_path / "vector_store"

    rows = [
        {"source_id": "SRC1", "scheme": "PM-KISAN", "file_path": str(existing_doc)},
        {"source_id": "SRC2", "scheme": "PM-KISAN", "file_path": "missing.pdf"},
    ]
    _write_csv(sources_csv, rows)

    report = build_corpus_index(
        sources_path=sources_csv,
        output_dir=output_dir,
        validate_only=True,
    )

    assert report["status"] == "validated_only"
    assert report["valid_count"] == 1
    assert report["missing_count"] == 1
    assert not output_dir.exists()


# ── Tests for Smoke-Testing and Retrieval ─────────────────────────────────────

def test_run_retrieval_smoke_test_mock(tmp_path: Path) -> None:
    output_dir = tmp_path / "vector_store"
    output_dir.mkdir()

    vstore = VectorStore(dimension=384)
    chunks = []
    schemes = [
        "PM-KISAN",
        "Ayushman Bharat PM-JAY",
        "PM Awas Yojana Urban",
        "PM Ujjwala Yojana",
        "National Scholarship Portal - CSSS",
    ]
    for i, sch in enumerate(schemes):
        c = Chunk(
            chunk_id=f"chk_{i}",
            text=f"Details for {sch} benefits and eligibility criteria.",
            source_file=f"file_{i}.pdf",
            file_type="pdf",
            start_page=1,
            end_page=1,
            chunk_index=0,
            metadata={"source_id": f"SRC_{i}", "scheme": sch, "authority_tier": 1},
        )
        chunks.append(c)

    mock_embedder = MockEmbeddingModel(dimension=384)
    res = mock_embedder.embed_chunks(chunks)
    vstore.add_embeddings(res)
    vstore.save(output_dir)

    success = run_retrieval_smoke_test(vector_store_dir=output_dir, embedder=mock_embedder)
    assert success is True


# ── Tests for CLI Argument Parsing ───────────────────────────────────────────

def test_cli_parsing() -> None:
    args = parse_args(["--validate-only", "--rebuild", "--batch-size", "64"])
    assert args.validate_only is True
    assert args.rebuild is True
    assert args.batch_size == 64


def test_cli_main_validate_only(tmp_path: Path) -> None:
    sources_csv = tmp_path / "sources.csv"
    _write_csv(sources_csv, [])
    exit_code = main(["--sources", str(sources_csv), "--validate-only"])
    assert exit_code == 0

