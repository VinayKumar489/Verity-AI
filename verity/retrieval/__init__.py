"""
verity.retrieval – vector store and hybrid retrieval.

Currently implemented
---------------------
  B6 vector store : VectorStore, VectorSearchResult, get_vector_store
  Exceptions      : VectorStoreError, DuplicateChunkError, InvalidVectorError,
                    VectorStoreLoadError, VectorStoreConsistencyError
"""
from verity.retrieval.vector_store import (
    VectorStore,
    VectorSearchResult,
    VectorStoreError,
    DuplicateChunkError,
    InvalidVectorError,
    VectorStoreLoadError,
    VectorStoreConsistencyError,
    get_vector_store,
)

__all__ = [
    "VectorStore",
    "VectorSearchResult",
    "VectorStoreError",
    "DuplicateChunkError",
    "InvalidVectorError",
    "VectorStoreLoadError",
    "VectorStoreConsistencyError",
    "get_vector_store",
]
