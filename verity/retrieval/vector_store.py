"""
verity/retrieval/vector_store.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
B6 – FAISS Vector Store Implementation.

Stores dense document embeddings and retrieves relevant evidence chunks using
inner-product (cosine similarity on L2-normalized vectors) search via FAISS.

Design decisions
----------------
- **faiss.IndexFlatIP** – Exact inner-product index. Since B5 outputs unit
  L2-normalized vectors, inner product is mathematically identical to cosine
  similarity, avoiding approximation errors.
- **Provenance preservation** – Stored Chunk objects and all B4 source metadata
  are preserved verbatim alongside index vectors.
- **Strict validation** – Rejects non-finite (NaN/Inf) vectors, dimension
  mismatches, non-float32 dtypes, and empty query vectors before touching FAISS.
- **Duplicate detection** – Tracks chunk IDs to prevent accidental duplicate
  insertions.
- **Safe persistence** – FAISS index is saved via native ``faiss.write_index``,
  while chunk metadata is saved in standard UTF-8 JSON. No unsafe pickle
  deserialization is used.

Public API
----------
  VectorStoreError              – Base exception for vector store operations.
  DuplicateChunkError           – Raised when attempting to insert duplicate chunk IDs.
  InvalidVectorError            – Raised when vectors have invalid dimensions or values.
  VectorStoreLoadError          – Raised when loading persisted files fails.
  VectorStoreConsistencyError   – Raised when index count and metadata count mismatch.
  VectorSearchResult            – Structured result object returned by search.
  VectorStore                   – Main FAISS vector store class.
  get_vector_store()            – Singleton/factory configured from settings.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

from verity.ingestion.chunker import Chunk
from verity.ingestion.embedder import EmbeddingResult

logger = logging.getLogger(__name__)

# Default persistence file names
INDEX_FILENAME = "faiss.index"
METADATA_FILENAME = "chunks.json"


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class VectorStoreError(Exception):
    """Base class for all vector store errors."""


class DuplicateChunkError(VectorStoreError):
    """Raised when attempting to insert an embedding whose chunk_id already exists."""


class InvalidVectorError(VectorStoreError):
    """Raised when input vectors are invalid (wrong dimension, NaN/Inf, empty)."""


class VectorStoreLoadError(VectorStoreError):
    """Raised when persisted index or metadata files are missing or unreadable."""


class VectorStoreConsistencyError(VectorStoreError):
    """Raised when the loaded FAISS index vector count mismatches metadata chunk count."""


# ── Search Result Structure ───────────────────────────────────────────────────

@dataclass(frozen=True)
class VectorSearchResult:
    """
    Search result containing similarity score and complete chunk provenance.

    Attributes
    ----------
    chunk_id    : Unique identifier of the chunk.
    text        : Cleaned text content of the chunk.
    score       : Cosine similarity score (inner product of L2-normalized vectors).
    source_file : Relative or absolute path to the source document.
    file_type   : "pdf" or "html".
    start_page  : Starting page number (1-based).
    end_page    : Ending page number (1-based).
    chunk_index : Zero-based sequential chunk index within the document.
    metadata    : All source metadata (scheme, dates, authority_tier, url, etc.).
    """

    chunk_id: str
    text: str
    score: float
    source_file: str
    file_type: str
    start_page: int
    end_page: int
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_chunk(cls, chunk: Chunk, score: float) -> "VectorSearchResult":
        """Build a VectorSearchResult from a Chunk and a similarity score."""
        return cls(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            score=float(score),
            source_file=chunk.source_file,
            file_type=chunk.file_type,
            start_page=chunk.start_page,
            end_page=chunk.end_page,
            chunk_index=chunk.chunk_index,
            metadata=dict(chunk.metadata),
        )


# ── Vector Store Implementation ───────────────────────────────────────────────

class VectorStore:
    """
    FAISS-based dense vector store for document chunk retrieval.

    Parameters
    ----------
    dimension : Vector embedding dimension (default 384 for multilingual-e5-small).
    """

    def __init__(self, dimension: int = 384) -> None:
        if dimension <= 0:
            raise ValueError(f"VectorStore dimension must be positive, got {dimension}")
        self._dimension = dimension
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(dimension)
        self._chunks: list[Chunk] = []
        self._chunk_ids: set[str] = set()
        self.manifest_embedding_model: str | None = None

    @property
    def dimension(self) -> int:
        """Embedding dimension expected by this store."""
        return self._dimension

    @property
    def size(self) -> int:
        """Total number of chunks currently stored in the index."""
        return len(self._chunks)

    def __len__(self) -> int:
        return self.size

    # ── Validation Helpers ────────────────────────────────────────────────────

    def _validate_vector_array(self, arr: np.ndarray, expected_dim: int, name: str = "Vector") -> np.ndarray:
        """Validate shape, type, and values of a 2D numpy vector array."""
        if arr.size == 0:
            raise InvalidVectorError(f"{name} cannot be empty.")

        if not np.issubdtype(arr.dtype, np.floating):
            raise InvalidVectorError(f"{name} dtype must be floating point, got {arr.dtype}.")

        # Convert to float32 contiguous array if needed
        if arr.dtype != np.float32 or not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr, dtype=np.float32)

        if not np.isfinite(arr).all():
            raise InvalidVectorError(f"{name} contains non-finite values (NaN or Inf).")

        if arr.ndim != 2 or arr.shape[1] != expected_dim:
            actual = arr.shape if arr.ndim == 2 else (arr.shape[0],)
            raise InvalidVectorError(
                f"{name} dimension mismatch: expected (*, {expected_dim}), got {actual}."
            )

        return arr

    # ── Core Operations ───────────────────────────────────────────────────────

    def add_embeddings(self, embeddings: Sequence[EmbeddingResult]) -> int:
        """
        Add a sequence of B5 ``EmbeddingResult`` objects into the FAISS index.

        Parameters
        ----------
        embeddings : Sequence of EmbeddingResult objects.

        Returns
        -------
        int : Number of newly inserted embeddings.

        Raises
        ------
        DuplicateChunkError : If any chunk_id is already present or duplicated in input.
        InvalidVectorError  : If any vector is invalid, non-finite, or wrong dimension.
        """
        if not embeddings:
            return 0

        # 1. Check for duplicate chunk IDs
        incoming_ids: set[str] = set()
        for item in embeddings:
            cid = item.chunk.chunk_id
            if cid in self._chunk_ids:
                raise DuplicateChunkError(
                    f"Chunk ID '{cid}' already exists in vector store."
                )
            if cid in incoming_ids:
                raise DuplicateChunkError(
                    f"Duplicate chunk ID '{cid}' found in incoming embeddings batch."
                )
            incoming_ids.add(cid)

        # 2. Extract and validate vectors
        vec_list: list[np.ndarray] = []
        for item in embeddings:
            v = item.vector
            if v.ndim == 1:
                v = v.reshape(1, -1)
            elif v.ndim != 2:
                raise InvalidVectorError(f"Vector for chunk '{item.chunk.chunk_id}' has invalid shape {v.shape}")
            vec_list.append(v)

        matrix = np.vstack(vec_list)
        matrix = self._validate_vector_array(matrix, self._dimension, name="Embedding vectors")

        # 3. Add to FAISS and internal chunk store
        self.index.add(matrix)
        for item in embeddings:
            self._chunks.append(item.chunk)
            self._chunk_ids.add(item.chunk.chunk_id)

        logger.debug("Added %d embeddings to VectorStore (new total: %d).", len(embeddings), self.size)
        return len(embeddings)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[VectorSearchResult]:
        """
        Search for the top-k most similar chunks for a given query embedding.

        Parameters
        ----------
        query_vector : 1-D or 2-D numpy array containing the query embedding.
        top_k        : Maximum number of candidate results to return (must be > 0).

        Returns
        -------
        list[VectorSearchResult] : Ranked list of matches with similarity scores.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

        if self.size == 0:
            return []

        # Prepare query vector
        q = np.asarray(query_vector)
        if q.ndim == 1:
            q = q.reshape(1, -1)

        q = self._validate_vector_array(q, self._dimension, name="Query vector")

        effective_k = min(top_k, self.size)
        distances, indices = self.index.search(q, effective_k)

        results: list[VectorSearchResult] = []
        for score, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS empty slot indicator
                continue
            chunk = self._chunks[idx]
            results.append(VectorSearchResult.from_chunk(chunk, score=float(score)))

        return results

    def reset(self) -> None:
        """Clear all stored embeddings, metadata, and reset the FAISS index."""
        self.index = faiss.IndexFlatIP(self._dimension)
        self._chunks.clear()
        self._chunk_ids.clear()
        logger.info("VectorStore reset to empty state.")

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, directory: str | Path, overwrite: bool = True) -> None:
        """
        Persist the FAISS index and chunk metadata to disk.

        Creates the directory if it does not exist.

        Files created:
        - ``<directory>/faiss.index`` : Native FAISS binary index.
        - ``<directory>/chunks.json`` : JSON-serialized chunk metadata and provenance.

        Parameters
        ----------
        directory : Directory path where files will be stored.
        overwrite : If False, raises FileExistsError if index or metadata exists.
        """
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)

        index_file = dir_path / INDEX_FILENAME
        meta_file = dir_path / METADATA_FILENAME

        if not overwrite:
            if index_file.exists():
                raise FileExistsError(f"Index file already exists: {index_file}")
            if meta_file.exists():
                raise FileExistsError(f"Metadata file already exists: {meta_file}")

        # 1. Write FAISS index
        faiss.write_index(self.index, str(index_file))

        # 2. Write metadata JSON
        meta_payload = {
            "version": 1,
            "dimension": self._dimension,
            "count": self.size,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "source_file": c.source_file,
                    "file_type": c.file_type,
                    "start_page": c.start_page,
                    "end_page": c.end_page,
                    "chunk_index": c.chunk_index,
                    "metadata": c.metadata,
                }
                for c in self._chunks
            ],
        }

        with open(meta_file, "w", encoding="utf-8") as fh:
            json.dump(meta_payload, fh, ensure_ascii=False, indent=2)

        logger.info("Persisted VectorStore (%d chunks) to '%s'.", self.size, dir_path)

    def load(self, directory: str | Path) -> None:
        """
        Load persisted FAISS index and chunk metadata from disk into this instance.

        Parameters
        ----------
        directory : Directory path where ``faiss.index`` and ``chunks.json`` reside.

        Raises
        ------
        VectorStoreLoadError        : If files are missing, unreadable, or corrupted.
        VectorStoreConsistencyError : If index vector count != metadata chunk count.
        """
        dir_path = Path(directory)
        index_file = dir_path / INDEX_FILENAME
        meta_file = dir_path / METADATA_FILENAME

        if not index_file.exists():
            raise VectorStoreLoadError(f"FAISS index file missing: {index_file}")
        if not meta_file.exists():
            raise VectorStoreLoadError(f"Chunks metadata file missing: {meta_file}")

        # 1. Read metadata JSON
        try:
            with open(meta_file, "r", encoding="utf-8") as fh:
                meta_payload = json.load(fh)
        except Exception as exc:
            raise VectorStoreLoadError(f"Failed to parse metadata JSON at '{meta_file}': {exc}") from exc

        stored_dim = meta_payload.get("dimension")
        if stored_dim != self._dimension:
            raise VectorStoreLoadError(
                f"Dimension mismatch in '{meta_file}': stored dimension is {stored_dim}, "
                f"expected {self._dimension}."
            )

        raw_chunks = meta_payload.get("chunks", [])
        loaded_chunks: list[Chunk] = []
        loaded_ids: set[str] = set()

        for c_dict in raw_chunks:
            chunk = Chunk(
                chunk_id=c_dict["chunk_id"],
                text=c_dict["text"],
                source_file=c_dict["source_file"],
                file_type=c_dict["file_type"],
                start_page=c_dict["start_page"],
                end_page=c_dict["end_page"],
                chunk_index=c_dict["chunk_index"],
                metadata=c_dict.get("metadata", {}),
            )
            loaded_chunks.append(chunk)
            loaded_ids.add(chunk.chunk_id)

        # 2. Read FAISS index
        try:
            loaded_index = faiss.read_index(str(index_file))
        except Exception as exc:
            raise VectorStoreLoadError(f"Failed to read FAISS index at '{index_file}': {exc}") from exc

        if loaded_index.d != self._dimension:
            raise VectorStoreLoadError(
                f"FAISS index dimension {loaded_index.d} does not match store dimension {self._dimension}."
            )

        # 3. Consistency check
        if loaded_index.ntotal != len(loaded_chunks):
            raise VectorStoreConsistencyError(
                f"Inconsistent count: index vector count ({loaded_index.ntotal}) "
                f"does not match metadata chunk count ({len(loaded_chunks)})."
            )

        # 4. Atomic update of state
        self.index = loaded_index
        self._chunks = loaded_chunks
        self._chunk_ids = loaded_ids

        # 5. Read build manifest if present
        manifest_file = dir_path / "build_manifest.json"
        if manifest_file.exists():
            try:
                with open(manifest_file, "r", encoding="utf-8") as fh:
                    manifest_data = json.load(fh)
                self.manifest_embedding_model = manifest_data.get("embedding_model")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not parse build_manifest.json at '%s': %s", manifest_file, exc)

        logger.info("Successfully loaded VectorStore (%d chunks, model=%s) from '%s'.", self.size, self.manifest_embedding_model, dir_path)

    @classmethod
    def from_persisted(
        cls,
        directory: str | Path,
        dimension: int = 384,
        expected_model: str | None = None,
    ) -> "VectorStore":
        """Factory method to instantiate and load a VectorStore from a persisted directory."""
        store = cls(dimension=dimension)
        store.load(directory)
        if expected_model and store.manifest_embedding_model and store.manifest_embedding_model != expected_model:
            raise VectorStoreLoadError(
                f"Embedding model mismatch: FAISS index at '{directory}' was built with "
                f"'{store.manifest_embedding_model}', but requested '{expected_model}'."
            )
        return store


# ── Module-level Factory ──────────────────────────────────────────────────────

def get_vector_store() -> VectorStore:
    """Return a VectorStore instance configured from runtime settings."""
    from verity.config import get_settings
    cfg = get_settings().vector_store
    return VectorStore(dimension=cfg.embedding_dimension)
