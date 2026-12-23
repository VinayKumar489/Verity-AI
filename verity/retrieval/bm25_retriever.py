"""
verity/retrieval/bm25_retriever.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
OPT-3 – BM25 Lexical Retriever Implementation.

Provides deterministic BM25 lexical retrieval over indexed document chunks,
complementing B5 dense embeddings via Reciprocal Rank Fusion (RRF).

Design decisions:
-----------------
- Deterministic tokenization: Standard lowercase word extraction with regex r"\\w+".
- Okapi BM25 scoring: k1=1.5, b=0.75, standard smoothed IDF log((N - n + 0.5) / (n + 0.5) + 1.0).
- Pure Python & NumPy: Zero external package dependencies (no rank_bm25 required).
- Provenance preservation: Returns standard VectorSearchResult instances carrying
  complete chunk metadata, start/end pages, and source file paths.
- Default-disabled: Only active when enable_bm25_hybrid_retrieval is True.
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from verity.retrieval.vector_store import VectorSearchResult

logger = logging.getLogger(__name__)

DEFAULT_CHUNKS_PATH = Path("data/vector_store/chunks.json")


class BM25Retriever:
    """
    Deterministic in-memory BM25 lexical retriever.
    """

    def __init__(
        self,
        chunks: Sequence[dict[str, Any]] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[dict[str, Any]] = []
        self._corpus_tokens: list[list[str]] = []
        self._doc_lens: list[int] = []
        self._avg_dl: float = 0.0
        self._idf: dict[str, float] = {}

        if chunks is not None:
            self.index_chunks(chunks)
        elif DEFAULT_CHUNKS_PATH.exists():
            try:
                with open(DEFAULT_CHUNKS_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                chunk_list = data.get("chunks", []) if isinstance(data, dict) else data
                self.index_chunks(chunk_list)
            except Exception as exc:
                logger.warning("Failed to load chunks for BM25Retriever from %s: %s", DEFAULT_CHUNKS_PATH, exc)

    @property
    def size(self) -> int:
        return len(self._chunks)

    def tokenize(self, text: str) -> list[str]:
        """Extract lowercase alphanumeric tokens."""
        if not text:
            return []
        return re.findall(r"\w+", text.lower())

    def index_chunks(self, chunks: Sequence[dict[str, Any]]) -> None:
        """Index a collection of chunk dictionaries."""
        self._chunks = list(chunks)
        self._corpus_tokens = [self.tokenize(c.get("text", "")) for c in self._chunks]
        self._doc_lens = [len(tokens) for tokens in self._corpus_tokens]
        n_docs = len(self._corpus_tokens)

        if n_docs == 0:
            self._avg_dl = 0.0
            self._idf = {}
            return

        self._avg_dl = sum(self._doc_lens) / n_docs

        df: Counter[str] = Counter()
        for tokens in self._corpus_tokens:
            df.update(set(tokens))

        self._idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        logger.debug("BM25Retriever indexed %d chunks (%d unique terms).", n_docs, len(self._idf))

    def search(self, query: str, top_k: int = 25) -> list[VectorSearchResult]:
        """
        Search corpus for query using Okapi BM25 and return top_k VectorSearchResult instances.
        """
        if not query or not self._chunks:
            return []

        q_tokens = self.tokenize(query)
        if not q_tokens:
            return []

        scores: list[tuple[float, int]] = []
        k1 = self.k1
        b = self.b
        avg_dl = self._avg_dl if self._avg_dl > 0 else 1.0

        for idx, tokens in enumerate(self._corpus_tokens):
            if not tokens:
                continue
            doc_len = self._doc_lens[idx]
            tf = Counter(tokens)
            doc_score = 0.0
            for term in q_tokens:
                if term in tf:
                    freq = tf[term]
                    idf = self._idf.get(term, 0.0)
                    denom = freq + k1 * (1.0 - b + b * (doc_len / avg_dl))
                    doc_score += idf * (freq * (k1 + 1.0)) / denom
            if doc_score > 0.0:
                scores.append((doc_score, idx))

        scores.sort(key=lambda x: x[0], reverse=True)
        top_matches = scores[:top_k]

        results: list[VectorSearchResult] = []
        for score, idx in top_matches:
            c = self._chunks[idx]
            results.append(
                VectorSearchResult(
                    chunk_id=c.get("chunk_id", f"bm25-chunk-{idx}"),
                    text=c.get("text", ""),
                    score=float(score),
                    source_file=c.get("source_file", ""),
                    file_type=c.get("file_type", "pdf"),
                    start_page=c.get("start_page", 1),
                    end_page=c.get("end_page", 1),
                    chunk_index=c.get("chunk_index", idx),
                    metadata=dict(c.get("metadata", {})),
                )
            )

        return results


_default_bm25_retriever: BM25Retriever | None = None


def get_bm25_retriever() -> BM25Retriever:
    """Return process-level singleton BM25Retriever."""
    global _default_bm25_retriever
    if _default_bm25_retriever is None:
        _default_bm25_retriever = BM25Retriever()
    return _default_bm25_retriever

