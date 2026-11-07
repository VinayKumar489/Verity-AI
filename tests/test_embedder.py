"""
tests/test_embedder.py
~~~~~~~~~~~~~~~~~~~~~~
Comprehensive test suite for B5 – Text Embedding Generation.

Tests mock the underlying SentenceTransformer to ensure the suite is:
- 100% offline (no model downloads during normal runs)
- Fast (runs in milliseconds)
- Deterministic

Coverage:
1.  Empty text handling (embed_texts([]))
2.  Empty chunk list handling (embed_chunks([]))
3.  Query prefix handling ("query: <text>")
4.  Passage prefix handling ("passage: <text>")
5.  Correct vector dimensions (384-d default or specified)
6.  Finite numerical values validation (catches NaN / Inf)
7.  Embedding normalization (unit L2 norm)
8.  Batch processing (splits into multiple encode calls)
9.  Input-order preservation
10. Output-count consistency
11. Chunk ID preservation in EmbeddingResult
12. Metadata preservation in EmbeddingResult
13. Invalid inputs (empty query, whitespace-only query)
14. Model loading behavior (lazy loading, cached instance)
15. No mutation of original Chunk objects
16. Dimension mismatch detection
17. EmbeddingResult equality and representation
18. Module-level convenience functions (embed_chunks, embed_query, embed_texts)
19. Package-level imports from verity.ingestion
20. Regression check: B1-B4 exports still intact
21. Optional integration test (skipped by default unless RUN_INTEGRATION=1)
"""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from verity.ingestion.chunker import Chunk
from verity.ingestion.embedder import (
    EmbeddingModel,
    EmbeddingResult,
    embed_chunks,
    embed_query,
    embed_texts,
    get_embedding_model,
)


# ── Helpers & Synthetic Data ──────────────────────────────────────────────────

def _make_chunk(chunk_id: str = "chunk-1", text: str = "Government text", **kwargs) -> Chunk:
    defaults = {
        "chunk_id": chunk_id,
        "text": text,
        "source_file": "data/raw/doc.pdf",
        "file_type": "pdf",
        "start_page": 1,
        "end_page": 1,
        "chunk_index": 0,
        "metadata": {"source_id": "SRC_1", "scheme": "PM-KISAN"},
    }
    defaults.update(kwargs)
    return Chunk(**defaults)


class MockSentenceTransformer:
    """Mock SentenceTransformer that returns deterministic unit-length vectors."""

    def __init__(self, model_name: str = "mock-e5", device: str = "cpu", dim: int = 384):
        self.model_name = model_name
        self.device = device
        self.dim = dim
        self.calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.calls.append(list(sentences))
        n = len(sentences)
        if n == 0:
            return np.empty((0, self.dim), dtype=np.float32)

        # Generate deterministic vectors based on string hash
        vecs = np.zeros((n, self.dim), dtype=np.float32)
        for i, s in enumerate(sentences):
            # Seed-like deterministic filling
            val = float(sum(ord(c) for c in s) % 100) + 1.0
            vecs[i, :] = val

        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs = vecs / norms

        return vecs


@pytest.fixture
def mock_embedder() -> tuple[EmbeddingModel, MockSentenceTransformer]:
    """Fixture providing an EmbeddingModel with a mocked SentenceTransformer backend."""
    model_instance = MockSentenceTransformer(dim=384)
    embedder = EmbeddingModel(
        model_name="intfloat/multilingual-e5-small",
        batch_size=2,
        normalize_embeddings=True,
        device="cpu",
        embedding_dim=384,
    )
    embedder._model = model_instance  # inject directly
    return embedder, model_instance


# ── Test Cases ────────────────────────────────────────────────────────────────

class TestEmptyInputs:
    def test_empty_texts_handling(self, mock_embedder):
        """Test 1: Empty text handling returns shape (0, dim)."""
        embedder, mock_backend = mock_embedder
        vecs = embedder.embed_texts([])
        assert isinstance(vecs, np.ndarray)
        assert vecs.shape == (0, 384)
        assert len(mock_backend.calls) == 0

    def test_empty_chunks_handling(self, mock_embedder):
        """Test 2: Empty chunk list returns empty list."""
        embedder, mock_backend = mock_embedder
        results = embedder.embed_chunks([])
        assert results == []
        assert len(mock_backend.calls) == 0


class TestPrefixHandling:
    def test_query_prefix_handling(self, mock_embedder):
        """Test 3: Query prefix handling wraps query in 'query: <text>'."""
        embedder, mock_backend = mock_embedder
        vec = embedder.embed_query("What is the benefit amount?")
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (384,)
        assert len(mock_backend.calls) == 1
        assert mock_backend.calls[0] == ["query: What is the benefit amount?"]

    def test_passage_prefix_handling(self, mock_embedder):
        """Test 4: Passage prefix handling wraps each chunk text in 'passage: <text>'."""
        embedder, mock_backend = mock_embedder
        chunks = [
            _make_chunk("c1", "First scheme guideline."),
            _make_chunk("c2", "Second scheme guideline."),
        ]
        results = embedder.embed_chunks(chunks)
        assert len(results) == 2
        assert mock_backend.calls[0] == [
            "passage: First scheme guideline.",
            "passage: Second scheme guideline.",
        ]


class TestVectorProperties:
    def test_correct_vector_dimensions(self, mock_embedder):
        """Test 5: Correct vector dimensions for chunks and queries."""
        embedder, _ = mock_embedder
        chunk = _make_chunk("c1", "Sample text")
        (res,) = embedder.embed_chunks([chunk])
        assert res.vector.shape == (384,)
        assert res.vector.dtype == np.float32

        q_vec = embedder.embed_query("Sample query")
        assert q_vec.shape == (384,)
        assert q_vec.dtype == np.float32

    def test_finite_numerical_values(self, mock_embedder):
        """Test 6: Validates vectors contain finite numerical values (no NaN or Inf)."""
        embedder, mock_backend = mock_embedder
        # Normal vectors are finite
        res = embedder.embed_texts(["Valid text"])
        assert np.isfinite(res).all()

        # Simulate model returning NaN
        def bad_encode(*args, **kwargs):
            return np.array([[np.nan] * 384], dtype=np.float32)

        mock_backend.encode = bad_encode
        with pytest.raises(ValueError, match="non-finite"):
            embedder.embed_texts(["Trigger NaN"])

    def test_embedding_normalization(self, mock_embedder):
        """Test 7: Vectors have unit L2 norm when normalize_embeddings is True."""
        embedder, _ = mock_embedder
        chunk = _make_chunk("c1", "Sample text")
        (res,) = embedder.embed_chunks([chunk])
        norm = np.linalg.norm(res.vector)
        assert np.isclose(norm, 1.0, atol=1e-5)


class TestBatchProcessing:
    def test_batch_processing_calls(self, mock_embedder):
        """Test 8: Texts are split into batches of size batch_size."""
        embedder, mock_backend = mock_embedder
        embedder.batch_size = 2
        texts = [f"Text {i}" for i in range(5)]
        embedder.embed_texts(texts)

        # 5 texts with batch_size=2 -> 3 calls: [2, 2, 1]
        assert len(mock_backend.calls) == 3
        assert len(mock_backend.calls[0]) == 2
        assert len(mock_backend.calls[1]) == 2
        assert len(mock_backend.calls[2]) == 1

    def test_input_order_preservation(self, mock_embedder):
        """Test 9: Output vectors and results preserve exact input order."""
        embedder, _ = mock_embedder
        embedder.batch_size = 2
        chunks = [_make_chunk(f"c{i}", f"Scheme paragraph {i}") for i in range(4)]
        results = embedder.embed_chunks(chunks)

        for i, res in enumerate(results):
            assert res.chunk.chunk_id == f"c{i}"
            assert res.chunk.text == f"Scheme paragraph {i}"

    def test_output_count_consistency(self, mock_embedder):
        """Test 10: Number of outputs matches number of inputs."""
        embedder, _ = mock_embedder
        for count in [0, 1, 3, 7]:
            chunks = [_make_chunk(f"c{i}", f"Text {i}") for i in range(count)]
            results = embedder.embed_chunks(chunks)
            assert len(results) == count


class TestProvenancePreservation:
    def test_chunk_id_preservation(self, mock_embedder):
        """Test 11: Chunk ID is preserved exactly."""
        embedder, _ = mock_embedder
        chunk = _make_chunk("doc-sha-12345", "Eligibility text")
        (res,) = embedder.embed_chunks([chunk])
        assert res.chunk.chunk_id == "doc-sha-12345"

    def test_metadata_preservation(self, mock_embedder):
        """Test 12: Source and ingestion metadata are preserved intact."""
        embedder, _ = mock_embedder
        chunk = _make_chunk(
            "c1",
            "Text",
            metadata={"source_id": "PMK_2020", "authority_tier": 1, "published_date": "2020-01-01"},
        )
        (res,) = embedder.embed_chunks([chunk])
        assert res.chunk.metadata == {
            "source_id": "PMK_2020",
            "authority_tier": 1,
            "published_date": "2020-01-01",
        }

    def test_no_mutation_of_original_chunks(self, mock_embedder):
        """Test 15: Original Chunk objects remain unmodified."""
        embedder, _ = mock_embedder
        original_meta = {"key": "value"}
        chunk = _make_chunk("c1", "Original text", metadata=original_meta)
        (res,) = embedder.embed_chunks([chunk])

        assert chunk.text == "Original text"
        assert not chunk.text.startswith("passage: ")
        assert chunk.metadata == {"key": "value"}
        assert res.chunk is chunk


class TestValidationAndErrors:
    def test_invalid_query_raises(self, mock_embedder):
        """Test 13: Empty or whitespace query raises ValueError."""
        embedder, _ = mock_embedder
        with pytest.raises(ValueError, match="non-empty"):
            embedder.embed_query("")
        with pytest.raises(ValueError, match="non-empty"):
            embedder.embed_query("   \t\n  ")

    def test_dimension_mismatch_raises(self):
        """Test 16: Expected dimension mismatch raises ValueError."""
        model_instance = MockSentenceTransformer(dim=512)
        embedder = EmbeddingModel(
            model_name="mock",
            embedding_dim=384,  # expects 384
        )
        embedder._model = model_instance
        with pytest.raises(ValueError, match="Expected embedding dimension 384"):
            embedder.embed_texts(["Test text"])


class TestModelLoadingAndSingleton:
    def test_model_lazy_loading(self):
        """Test 14: Model is only loaded on first access and cached."""
        embedder = EmbeddingModel(model_name="intfloat/multilingual-e5-small")
        assert embedder._model is None

        with patch("sentence_transformers.SentenceTransformer") as mock_st:
            mock_inst = MockSentenceTransformer()
            mock_st.return_value = mock_inst

            m1 = embedder._get_model()
            m2 = embedder._get_model()

            assert m1 is m2
            assert mock_st.call_count == 1

    def test_embedding_result_equality(self):
        """Test 17: EmbeddingResult equality and representation."""
        chunk = _make_chunk("c1", "Text")
        vec1 = np.array([0.1, 0.2], dtype=np.float32)
        vec2 = np.array([0.1, 0.2], dtype=np.float32)
        vec3 = np.array([0.3, 0.4], dtype=np.float32)

        r1 = EmbeddingResult(chunk, vec1)
        r2 = EmbeddingResult(chunk, vec2)
        r3 = EmbeddingResult(chunk, vec3)

        assert r1 == r2
        assert r1 != r3
        assert r1 != "not an EmbeddingResult"

    def test_module_level_convenience_functions(self):
        """Test 18: embed_chunks, embed_query, embed_texts call the singleton."""
        with patch("verity.ingestion.embedder.get_embedding_model") as mock_get:
            mock_em = MagicMock()
            mock_get.return_value = mock_em

            chunk = _make_chunk()
            embed_chunks([chunk])
            mock_em.embed_chunks.assert_called_once_with([chunk])

            embed_query("Test query")
            mock_em.embed_query.assert_called_once_with("Test query")

            embed_texts(["Text"])
            mock_em.embed_texts.assert_called_once_with(["Text"])


class TestExportsAndRegressions:
    def test_package_level_imports_b5(self):
        """Test 19: All B5 symbols importable from verity.ingestion."""
        from verity.ingestion import (
            EmbeddingModel,
            EmbeddingResult,
            embed_chunks,
            embed_query,
            embed_texts,
            get_embedding_model,
        )
        assert EmbeddingModel is not None
        assert EmbeddingResult is not None

    def test_package_level_regressions_b1_b4(self):
        """Test 20: Regression check that B1-B4 exports remain intact."""
        from verity.ingestion import (
            # B1
            LoadedDocument,
            PageContent,
            load_document,
            load_html,
            load_pdf,
            # B2
            clean_document,
            clean_text,
            normalize_unicode,
            remove_control_characters,
            normalize_whitespace,
            # B3
            Chunk,
            chunk_document,
            chunk_text,
            DEFAULT_CHUNK_SIZE,
            DEFAULT_CHUNK_OVERLAP,
            # B4
            SourceMetadata,
            MetadataError,
            MetadataLoadError,
            DuplicateSourceIdError,
            UnmatchedDocumentError,
            AmbiguousMatchError,
            load_sources_csv,
            find_source,
            enrich_chunks,
        )
        assert load_document is not None
        assert clean_document is not None
        assert chunk_document is not None
        assert load_sources_csv is not None


# ── Optional Integration Test ─────────────────────────────────────────────────

@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="Integration test with actual model download skipped unless RUN_INTEGRATION=1",
)
def test_real_model_integration():
    """Test 21: Runs with the real intfloat/multilingual-e5-small model."""
    embedder = EmbeddingModel(
        model_name="intfloat/multilingual-e5-small",
        device="cpu",
        embedding_dim=384,
    )
    chunk = _make_chunk(text="प्रधान मंत्री किसान सम्मान निधि (PM-KISAN)")
    results = embedder.embed_chunks([chunk])
    assert len(results) == 1
    assert results[0].vector.shape == (384,)
    assert np.isclose(np.linalg.norm(results[0].vector), 1.0, atol=1e-5)

    q_vec = embedder.embed_query("What is PM-KISAN?")
    assert q_vec.shape == (384,)
    assert np.isclose(np.linalg.norm(q_vec), 1.0, atol=1e-5)
