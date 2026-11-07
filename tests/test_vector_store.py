"""
tests/test_vector_store.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive test suite for B6 – FAISS Vector Store Implementation.

Uses synthetic L2-normalized float32 vectors to ensure fast, deterministic,
and 100% offline testing.

Test coverage:
1.  Empty vector store properties (size=0, empty search)
2.  Add one embedding
3.  Add multiple embeddings
4.  Correct vector dimension
5.  Invalid vector dimension (at init and at insertion)
6.  NaN and Inf rejection in embeddings
7.  Duplicate chunk ID handling (both within batch and across batches)
8.  Search functionality and ranking
9.  Correct top-k results
10. Similarity score correctness (exact dot product)
11. k greater than index size
12. Empty index search returns empty list
13. Query validation (empty, NaN, Inf, wrong dimension, non-positive top_k)
14. Metadata preservation in results
15. Chunk text preservation in results
16. Source metadata preservation in results
17. Save functionality (creates faiss.index and chunks.json)
18. Load functionality (restores index and chunks)
19. Search after reloading (same ranking and scores)
20. Missing index file handling (VectorStoreLoadError)
21. Missing metadata file handling (VectorStoreLoadError)
22. Inconsistent metadata/index count (VectorStoreConsistencyError)
23. Reset functionality
24. No data loss during normal insertion
25. Overwrite protection on save
26. Factory helper get_vector_store()
27. Package-level imports from verity.retrieval
28. Regression check for B1-B5 symbols
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pytest

from verity.ingestion.chunker import Chunk
from verity.ingestion.embedder import EmbeddingResult
from verity.retrieval import (
    DuplicateChunkError,
    InvalidVectorError,
    VectorSearchResult,
    VectorStore,
    VectorStoreConsistencyError,
    VectorStoreError,
    VectorStoreLoadError,
    get_vector_store,
)


# ── Synthetic Helpers ─────────────────────────────────────────────────────────

def _make_chunk(chunk_id: str, text: str = "Government text", **kwargs) -> Chunk:
    defaults: dict[str, Any] = {
        "chunk_id": chunk_id,
        "text": text,
        "source_file": "data/raw/doc.pdf",
        "file_type": "pdf",
        "start_page": 1,
        "end_page": 2,
        "chunk_index": 0,
        "metadata": {
            "source_id": "SRC_001",
            "scheme": "PM-KISAN",
            "authority_tier": 1,
            "published_date": "2020-01-01",
        },
    }
    defaults.update(kwargs)
    return Chunk(**defaults)


def _make_unit_vector(dim: int, hot_idx: int) -> np.ndarray:
    """Return a 1D unit vector with 1.0 at hot_idx and 0 elsewhere."""
    v = np.zeros(dim, dtype=np.float32)
    v[hot_idx % dim] = 1.0
    return v


def _make_embedding(chunk_id: str, text: str, dim: int = 384, hot_idx: int = 0, **meta) -> EmbeddingResult:
    chunk = _make_chunk(chunk_id, text, **meta)
    vec = _make_unit_vector(dim, hot_idx)
    return EmbeddingResult(chunk=chunk, vector=vec)


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestEmptyVectorStore:
    def test_empty_store_initial_state(self):
        """Test 1: Store starts empty with correct dimension."""
        store = VectorStore(dimension=384)
        assert store.size == 0
        assert len(store) == 0
        assert store.dimension == 384

    def test_empty_store_search_returns_empty(self):
        """Test 12: Searching an empty index returns empty list without error."""
        store = VectorStore(dimension=384)
        q = _make_unit_vector(384, 0)
        results = store.search(q, top_k=5)
        assert results == []


class TestInsertion:
    def test_add_one_embedding(self):
        """Test 2: Adding one embedding increments size and succeeds."""
        store = VectorStore(dimension=384)
        item = _make_embedding("c1", "Text 1", dim=384, hot_idx=0)
        count = store.add_embeddings([item])
        assert count == 1
        assert store.size == 1

    def test_add_multiple_embeddings(self):
        """Test 3: Adding multiple embeddings inserts all and preserves size."""
        store = VectorStore(dimension=384)
        items = [
            _make_embedding(f"c{i}", f"Text {i}", dim=384, hot_idx=i)
            for i in range(5)
        ]
        count = store.add_embeddings(items)
        assert count == 5
        assert store.size == 5

    def test_add_empty_list_returns_zero(self):
        store = VectorStore(dimension=384)
        count = store.add_embeddings([])
        assert count == 0
        assert store.size == 0

    def test_correct_vector_dimension(self):
        """Test 4: Correct vector dimension is accepted."""
        store = VectorStore(dimension=128)
        item = _make_embedding("c1", "Text", dim=128, hot_idx=0)
        assert store.add_embeddings([item]) == 1

    def test_invalid_vector_dimension_at_init(self):
        with pytest.raises(ValueError, match="positive"):
            VectorStore(dimension=0)
        with pytest.raises(ValueError, match="positive"):
            VectorStore(dimension=-5)

    def test_invalid_vector_dimension_at_insertion(self):
        """Test 5: Vector with wrong dimension raises InvalidVectorError."""
        store = VectorStore(dimension=384)
        item = _make_embedding("c1", "Text", dim=128)  # wrong dimension
        with pytest.raises(InvalidVectorError, match="dimension mismatch"):
            store.add_embeddings([item])

    def test_nan_vector_rejection(self):
        """Test 6: NaN vectors are rejected."""
        store = VectorStore(dimension=384)
        chunk = _make_chunk("c1", "Text")
        vec = np.full(384, np.nan, dtype=np.float32)
        item = EmbeddingResult(chunk=chunk, vector=vec)
        with pytest.raises(InvalidVectorError, match="non-finite"):
            store.add_embeddings([item])

    def test_inf_vector_rejection(self):
        """Test 6b: Inf vectors are rejected."""
        store = VectorStore(dimension=384)
        chunk = _make_chunk("c1", "Text")
        vec = np.full(384, np.inf, dtype=np.float32)
        item = EmbeddingResult(chunk=chunk, vector=vec)
        with pytest.raises(InvalidVectorError, match="non-finite"):
            store.add_embeddings([item])

    def test_duplicate_chunk_id_in_same_batch(self):
        """Test 7a: Duplicate chunk IDs in the same incoming batch raise DuplicateChunkError."""
        store = VectorStore(dimension=384)
        item1 = _make_embedding("c1", "Text A", dim=384)
        item2 = _make_embedding("c1", "Text B", dim=384)
        with pytest.raises(DuplicateChunkError, match="Duplicate chunk ID 'c1'"):
            store.add_embeddings([item1, item2])
        assert store.size == 0  # no partial insert

    def test_duplicate_chunk_id_across_batches(self):
        """Test 7b: Inserting an existing chunk ID raises DuplicateChunkError."""
        store = VectorStore(dimension=384)
        item1 = _make_embedding("c1", "Text A", dim=384)
        store.add_embeddings([item1])

        item2 = _make_embedding("c1", "Text A again", dim=384)
        with pytest.raises(DuplicateChunkError, match="already exists"):
            store.add_embeddings([item2])
        assert store.size == 1

    def test_no_data_loss_during_normal_insertion(self):
        """Test 24: Multiple batches accumulate without loss or corruption."""
        store = VectorStore(dimension=384)
        for b in range(3):
            items = [_make_embedding(f"c_{b}_{i}", f"Text {b}_{i}", dim=384) for i in range(4)]
            store.add_embeddings(items)
        assert store.size == 12


class TestSearchFunctionality:
    def test_search_and_ranking(self):
        """Test 8 & 9: Search returns top-k ranked by similarity."""
        store = VectorStore(dimension=4)
        # c0 has 1.0 at index 0 (perfect match for query [1, 0, 0, 0])
        # c1 has 1.0 at index 1 (orthongonal, score 0.0)
        # c2 has 1.0 at index 2 (orthongonal, score 0.0)
        items = [
            _make_embedding("c0", "Match", dim=4, hot_idx=0),
            _make_embedding("c1", "Orthogonal 1", dim=4, hot_idx=1),
            _make_embedding("c2", "Orthogonal 2", dim=4, hot_idx=2),
        ]
        store.add_embeddings(items)

        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        results = store.search(query, top_k=2)

        assert len(results) == 2
        assert results[0].chunk_id == "c0"
        assert np.isclose(results[0].score, 1.0, atol=1e-5)

    def test_similarity_score_correctness(self):
        """Test 10: Inner product matches expected mathematical dot product."""
        store = VectorStore(dimension=2)
        # Vector at 45 degrees: [1/sqrt(2), 1/sqrt(2)]
        val = np.float32(1.0 / np.sqrt(2))
        v1 = np.array([val, val], dtype=np.float32)
        item = EmbeddingResult(chunk=_make_chunk("c1", "Diagonal"), vector=v1)
        store.add_embeddings([item])

        # Query along x axis: [1.0, 0.0] -> dot product should be 1/sqrt(2) ~ 0.7071
        q = np.array([1.0, 0.0], dtype=np.float32)
        results = store.search(q, top_k=1)
        assert len(results) == 1
        assert np.isclose(results[0].score, val, atol=1e-5)

    def test_k_greater_than_index_size(self):
        """Test 11: Requesting top_k > store.size returns exactly store.size results."""
        store = VectorStore(dimension=4)
        items = [
            _make_embedding("c0", "T0", dim=4, hot_idx=0),
            _make_embedding("c1", "T1", dim=4, hot_idx=1),
        ]
        store.add_embeddings(items)
        results = store.search(_make_unit_vector(4, 0), top_k=10)
        assert len(results) == 2

    def test_query_validation(self):
        """Test 13: Query validation catches invalid arguments."""
        store = VectorStore(dimension=4)
        store.add_embeddings([_make_embedding("c1", "T", dim=4)])

        # Non-positive top_k
        with pytest.raises(ValueError, match="positive"):
            store.search(_make_unit_vector(4, 0), top_k=0)
        with pytest.raises(ValueError, match="positive"):
            store.search(_make_unit_vector(4, 0), top_k=-1)

        # Empty vector
        with pytest.raises(InvalidVectorError, match="empty"):
            store.search(np.array([], dtype=np.float32))

        # NaN query
        with pytest.raises(InvalidVectorError, match="non-finite"):
            store.search(np.array([np.nan, 0, 0, 0], dtype=np.float32))

        # Inf query
        with pytest.raises(InvalidVectorError, match="non-finite"):
            store.search(np.array([np.inf, 0, 0, 0], dtype=np.float32))

        # Dimension mismatch
        with pytest.raises(InvalidVectorError, match="dimension mismatch"):
            store.search(np.array([1.0, 0.0], dtype=np.float32))  # dim 2 vs 4


class TestProvenancePreservation:
    def test_metadata_and_provenance_preservation(self):
        """Tests 14, 15, 16: Result structure preserves all provenance fields."""
        store = VectorStore(dimension=4)
        chunk = _make_chunk(
            "doc-123",
            text="PM Kisan beneficiary eligibility criteria.",
            source_file="data/raw/pm_kisan/guidelines.pdf",
            file_type="pdf",
            start_page=3,
            end_page=4,
            chunk_index=2,
            metadata={
                "source_id": "PMK_2020",
                "scheme": "PM-KISAN",
                "authority_tier": 1,
                "domain": "pmkisan.gov.in",
            },
        )
        item = EmbeddingResult(chunk=chunk, vector=_make_unit_vector(4, 0))
        store.add_embeddings([item])

        results = store.search(_make_unit_vector(4, 0), top_k=1)
        assert len(results) == 1
        res = results[0]

        assert res.chunk_id == "doc-123"
        assert res.text == "PM Kisan beneficiary eligibility criteria."
        assert res.source_file == "data/raw/pm_kisan/guidelines.pdf"
        assert res.file_type == "pdf"
        assert res.start_page == 3
        assert res.end_page == 4
        assert res.chunk_index == 2
        assert res.metadata["source_id"] == "PMK_2020"
        assert res.metadata["authority_tier"] == 1
        assert res.metadata["domain"] == "pmkisan.gov.in"


class TestPersistence:
    def test_save_and_load_round_trip(self, tmp_path: Path):
        """Test 17, 18, 19: Save and load round-trip preserves index and results."""
        save_dir = tmp_path / "vs_test"
        store = VectorStore(dimension=4)
        items = [
            _make_embedding("c0", "Text 0", dim=4, hot_idx=0),
            _make_embedding("c1", "Text 1", dim=4, hot_idx=1),
        ]
        store.add_embeddings(items)
        store.save(save_dir)

        assert (save_dir / "faiss.index").exists()
        assert (save_dir / "chunks.json").exists()

        # Load into new instance
        loaded_store = VectorStore.from_persisted(save_dir, dimension=4)
        assert loaded_store.size == 2
        assert loaded_store.dimension == 4

        # Search after reloading yields identical result
        results = loaded_store.search(_make_unit_vector(4, 0), top_k=1)
        assert len(results) == 1
        assert results[0].chunk_id == "c0"
        assert np.isclose(results[0].score, 1.0, atol=1e-5)

    def test_overwrite_protection_on_save(self, tmp_path: Path):
        """Test 25: Save with overwrite=False raises FileExistsError."""
        save_dir = tmp_path / "vs_protect"
        store = VectorStore(dimension=4)
        store.save(save_dir)

        with pytest.raises(FileExistsError):
            store.save(save_dir, overwrite=False)

    def test_missing_index_file(self, tmp_path: Path):
        """Test 20: Missing faiss.index raises VectorStoreLoadError."""
        save_dir = tmp_path / "missing_idx"
        save_dir.mkdir()
        (save_dir / "chunks.json").write_text("{}", encoding="utf-8")

        store = VectorStore(dimension=4)
        with pytest.raises(VectorStoreLoadError, match="index file missing"):
            store.load(save_dir)

    def test_missing_metadata_file(self, tmp_path: Path):
        """Test 21: Missing chunks.json raises VectorStoreLoadError."""
        save_dir = tmp_path / "missing_meta"
        save_dir.mkdir()
        empty_index = faiss.IndexFlatIP(4)
        faiss.write_index(empty_index, str(save_dir / "faiss.index"))

        store = VectorStore(dimension=4)
        with pytest.raises(VectorStoreLoadError, match="metadata file missing"):
            store.load(save_dir)

    def test_dimension_mismatch_on_load(self, tmp_path: Path):
        save_dir = tmp_path / "dim_mismatch"
        store = VectorStore(dimension=4)
        store.save(save_dir)

        # Try loading with dimension 8
        store_8 = VectorStore(dimension=8)
        with pytest.raises(VectorStoreLoadError, match="Dimension mismatch"):
            store_8.load(save_dir)

    def test_inconsistent_index_metadata_count(self, tmp_path: Path):
        """Test 22: Mismatch between index vector count and metadata chunks raises VectorStoreConsistencyError."""
        save_dir = tmp_path / "inconsistent"
        store = VectorStore(dimension=4)
        store.add_embeddings([_make_embedding("c1", "Text", dim=4)])
        store.save(save_dir)

        # Manually alter chunks.json to have empty chunks list
        meta_file = save_dir / "chunks.json"
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        data["chunks"] = []  # metadata has 0, index has 1
        meta_file.write_text(json.dumps(data), encoding="utf-8")

        store2 = VectorStore(dimension=4)
        with pytest.raises(VectorStoreConsistencyError, match="Inconsistent count"):
            store2.load(save_dir)


class TestResetAndLifecycle:
    def test_reset_clears_store(self):
        """Test 23: Reset empties index and chunk cache."""
        store = VectorStore(dimension=4)
        store.add_embeddings([_make_embedding("c1", "Text", dim=4)])
        assert store.size == 1

        store.reset()
        assert store.size == 0
        assert store.search(_make_unit_vector(4, 0)) == []

        # Re-adding c1 after reset succeeds (duplicate set was cleared)
        store.add_embeddings([_make_embedding("c1", "Text again", dim=4)])
        assert store.size == 1


class TestFactoryAndExports:
    def test_get_vector_store_factory(self):
        """Test 26: Factory builds VectorStore configured from runtime settings."""
        store = get_vector_store()
        assert isinstance(store, VectorStore)
        assert store.dimension == 384

    def test_package_level_imports_b6(self):
        """Test 27: All B6 symbols importable from verity.retrieval."""
        from verity.retrieval import (
            VectorStore,
            VectorSearchResult,
            VectorStoreError,
            DuplicateChunkError,
            InvalidVectorError,
            VectorStoreLoadError,
            VectorStoreConsistencyError,
            get_vector_store,
        )
        assert VectorStore is not None
        assert VectorSearchResult is not None

    def test_regression_imports_b1_b5(self):
        """Test 28: Regression check that B1-B5 exports are undisturbed."""
        from verity.ingestion import (
            load_document,
            clean_document,
            chunk_document,
            load_sources_csv,
            embed_chunks,
        )
        assert load_document is not None
        assert clean_document is not None
        assert chunk_document is not None
        assert load_sources_csv is not None
        assert embed_chunks is not None

