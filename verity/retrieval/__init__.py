"""
verity.retrieval – vector store, evidence retrieval, and evidence ranking.

Currently implemented
---------------------
  B6 vector store     : VectorStore, VectorSearchResult, get_vector_store
  Exceptions          : VectorStoreError, DuplicateChunkError, InvalidVectorError,
                        VectorStoreLoadError, VectorStoreConsistencyError
  C3 retriever        : EvidenceResult, EvidenceFilter, RetrievalQueryBuilder,
                        EvidenceRetriever, retrieve_evidence, retrieve_evidence_batch,
                        get_evidence_retriever
  C5 ranker           : RankedEvidence, RankedEvidenceSet, EvidenceRankerConfig,
                        EvidenceRanker, rank_evidence, rank_evidence_batch,
                        get_evidence_ranker
  Exceptions          : RankerError, MismatchedClaimError, DuplicateEvidenceError,
                        InvalidRankingScoreError, InvalidRankerConfigError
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
from verity.retrieval.retriever import (
    EvidenceResult,
    EvidenceFilter,
    RetrievalQueryBuilder,
    EvidenceRetriever,
    retrieve_evidence,
    retrieve_evidence_batch,
    get_evidence_retriever,
)
from verity.retrieval.ranker import (
    RankedEvidence,
    RankedEvidenceSet,
    EvidenceRankerConfig,
    EvidenceRanker,
    rank_evidence,
    rank_evidence_batch,
    get_evidence_ranker,
    RankerError,
    MismatchedClaimError,
    DuplicateEvidenceError,
    InvalidRankingScoreError,
    InvalidRankerConfigError,
)

__all__ = [
    # B6 – Vector Store
    "VectorStore",
    "VectorSearchResult",
    "VectorStoreError",
    "DuplicateChunkError",
    "InvalidVectorError",
    "VectorStoreLoadError",
    "VectorStoreConsistencyError",
    "get_vector_store",
    # C3 – Evidence Retriever
    "EvidenceResult",
    "EvidenceFilter",
    "RetrievalQueryBuilder",
    "EvidenceRetriever",
    "retrieve_evidence",
    "retrieve_evidence_batch",
    "get_evidence_retriever",
    # C5 – Evidence Ranker
    "RankedEvidence",
    "RankedEvidenceSet",
    "EvidenceRankerConfig",
    "EvidenceRanker",
    "rank_evidence",
    "rank_evidence_batch",
    "get_evidence_ranker",
    "RankerError",
    "MismatchedClaimError",
    "DuplicateEvidenceError",
    "InvalidRankingScoreError",
    "InvalidRankerConfigError",
]
