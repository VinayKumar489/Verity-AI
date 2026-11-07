"""
verity/ingestion/embedder.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
B5 – Text Embedding Generation.

Converts enriched document chunks into dense vector representations suitable
for semantic search.  Uses ``sentence-transformers`` with the
``intfloat/multilingual-e5-small`` model (or any model configured in
``configs/default.yaml``).

Design decisions
----------------
- **E5 input prefixes** – the multilingual-E5 family was trained with text
  prefixes: passages are wrapped as ``"passage: <text>"`` and queries as
  ``"query: <text>"``.  Applying the wrong prefix degrades accuracy, so the
  public API uses separate methods to enforce correctness.
- **Lazy model loading** – the ``SentenceTransformer`` model is loaded once,
  on the first call, and cached as an instance attribute.  Repeated calls do
  not reload the model weights.
- **Normalised L2 embeddings** – vectors are L2-normalised so that cosine
  similarity reduces to a dot-product, which is what Chroma (and most ANN
  indices) expect.
- **Finite-value validation** – embeddings are checked for NaN / Inf after
  generation so that corrupted outputs are caught immediately rather than
  silently polluting the index.
- **Batch processing** – the corpus is split into batches of ``batch_size``
  chunks before encoding.  This keeps peak RAM proportional to the batch size
  rather than the whole corpus.
- **Immutable chunks** – ``embed_chunks`` builds new ``ChunkEmbedding`` result
  objects; the original ``Chunk`` objects are never mutated.
- **Config-driven** – model name, batch size, normalise flag, and device are
  all read from ``verity.config.get_settings().embedding``.  Nothing is
  hardcoded.

Public API
----------
  EmbeddingResult         – Dataclass pairing a Chunk with its numpy vector.
  EmbeddingModel          – Wraps SentenceTransformer; exposes embed_* methods.
  embed_chunks(chunks)    – Embed a list of Chunks (passage prefix).
  embed_query(text)       – Embed a search query string (query prefix).
  embed_texts(texts)      – Embed arbitrary strings (no prefix added).
  get_embedding_model()   – Return the singleton EmbeddingModel.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from verity.ingestion.chunker import Chunk

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent

# ── E5 input prefixes ─────────────────────────────────────────────────────────
_PASSAGE_PREFIX: str = "passage: "
_QUERY_PREFIX: str = "query: "


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EmbeddingResult:
    """
    Pairs a :class:`~verity.ingestion.chunker.Chunk` with its dense vector.

    Attributes
    ----------
    chunk    : The original (umodified) Chunk object.
    vector   : 1-D float32 numpy array of length *embedding_dim*.
    """

    chunk: Chunk
    vector: np.ndarray

    # numpy arrays are not hashable, so we disable __hash__ on the dataclass
    # by declaring it explicitly (frozen=True would otherwise auto-generate one)
    def __hash__(self) -> int:  # type: ignore[override]
        return id(self)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EmbeddingResult):
            return NotImplemented
        return self.chunk == other.chunk and np.array_equal(self.vector, other.vector)


# ── Main embedding model class ────────────────────────────────────────────────

class EmbeddingModel:
    """
    Thin wrapper around :class:`sentence_transformers.SentenceTransformer`.

    Parameters
    ----------
    model_name          : HuggingFace model identifier.
    batch_size          : Number of texts encoded per forward pass.
    normalize_embeddings: Whether to L2-normalise output vectors.
    device              : PyTorch device string (``"cpu"`` by default).
    embedding_dim       : Expected vector dimension; validated after encoding.
                          Pass ``None`` to skip dimension validation.
    """

    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        device: str = "cpu",
        embedding_dim: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self.embedding_dim = embedding_dim
        self._model: SentenceTransformer | None = None

    # ── Lazy model loader ─────────────────────────────────────────────────────

    def _get_model(self) -> "SentenceTransformer":
        """Load the SentenceTransformer model on first access (lazy load)."""
        if self._model is None:
            if "HF_HOME" not in os.environ:
                os.environ["HF_HOME"] = str(_PROJECT_ROOT / "cache" / "huggingface")
            from sentence_transformers import SentenceTransformer  # local import – heavy
            logger.info("Loading embedding model '%s' on device '%s'.", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
            logger.info("Embedding model loaded. Embedding dimension: %d.", self._get_dim())
        return self._model

    def _get_dim(self) -> int:
        """Return the actual output dimension from the loaded model."""
        assert self._model is not None
        return int(self._model.get_sentence_embedding_dimension())  # type: ignore[arg-type]

    # ── Core encoding ─────────────────────────────────────────────────────────

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Encode *texts* and return a 2-D float32 array of shape
        ``(len(texts), embedding_dim)``.

        No E5 prefixes are applied – callers are responsible for passing
        already-prefixed strings when needed.

        Parameters
        ----------
        texts : List of strings to encode.  May be empty (returns shape
                ``(0, embedding_dim)``).

        Raises
        ------
        ValueError : If any embedding contains non-finite values, or if the
                     output dimension does not match ``self.embedding_dim``.
        """
        if not texts:
            dim = self.embedding_dim or 384
            return np.empty((0, dim), dtype=np.float32)

        model = self._get_model()

        all_vecs: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vecs: np.ndarray = model.encode(
                batch,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            all_vecs.append(vecs)

        result = np.vstack(all_vecs).astype(np.float32)

        # Validate finite values
        if not np.isfinite(result).all():
            raise ValueError(
                "Embedding output contains non-finite values (NaN or Inf). "
                "Check the model and input texts."
            )

        # Validate dimension
        actual_dim = result.shape[1]
        if self.embedding_dim is not None and actual_dim != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, "
                f"but model returned {actual_dim}."
            )

        return result

    # ── Public API ────────────────────────────────────────────────────────────

    def embed_chunks(self, chunks: list[Chunk]) -> list[EmbeddingResult]:
        """
        Embed a list of :class:`~verity.ingestion.chunker.Chunk` objects.

        Each chunk's text is prefixed with ``"passage: "`` as required by the
        E5 model family.  The original ``Chunk`` objects are **not** mutated.

        Parameters
        ----------
        chunks : List of chunks to embed.

        Returns
        -------
        List of :class:`EmbeddingResult` objects in the **same order** as the
        input, guaranteed to be the same length as *chunks*.
        """
        if not chunks:
            return []

        prefixed = [_PASSAGE_PREFIX + chunk.text for chunk in chunks]
        matrix = self.embed_texts(prefixed)

        assert len(matrix) == len(chunks), (
            f"Embedding count mismatch: got {len(matrix)}, expected {len(chunks)}"
        )

        return [
            EmbeddingResult(chunk=chunk, vector=matrix[i])
            for i, chunk in enumerate(chunks)
        ]

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single search *query* string.

        Applies the ``"query: "`` prefix required by the E5 model family.

        Parameters
        ----------
        query : Raw user question (without any prefix).

        Returns
        -------
        1-D float32 numpy array of shape ``(embedding_dim,)``.

        Raises
        ------
        ValueError : If *query* is empty or whitespace-only.
        """
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        prefixed = _QUERY_PREFIX + query
        matrix = self.embed_texts([prefixed])
        return matrix[0]


# ── Module-level singleton ────────────────────────────────────────────────────

_singleton: EmbeddingModel | None = None


def get_embedding_model() -> EmbeddingModel:
    """
    Return the process-level singleton :class:`EmbeddingModel`.

    Configuration is read from ``verity.config.get_settings().embedding``.
    The model is instantiated on the first call and reused thereafter.
    """
    global _singleton
    if _singleton is None:
        from verity.config import get_settings  # local import to avoid circular
        cfg = get_settings().embedding
        _singleton = EmbeddingModel(
            model_name=cfg.model_name,
            batch_size=cfg.batch_size,
            normalize_embeddings=cfg.normalize_embeddings,
            device=cfg.device,
            embedding_dim=cfg.embedding_dim,
        )
    return _singleton


# ── Convenience module-level functions ────────────────────────────────────────

def embed_chunks(chunks: list[Chunk]) -> list[EmbeddingResult]:
    """
    Embed *chunks* using the singleton model.  Shorthand for
    ``get_embedding_model().embed_chunks(chunks)``.
    """
    return get_embedding_model().embed_chunks(chunks)


def embed_query(query: str) -> np.ndarray:
    """
    Embed *query* using the singleton model.  Shorthand for
    ``get_embedding_model().embed_query(query)``.
    """
    return get_embedding_model().embed_query(query)


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Embed arbitrary *texts* using the singleton model (no prefix applied).
    Shorthand for ``get_embedding_model().embed_texts(texts)``.
    """
    return get_embedding_model().embed_texts(texts)

