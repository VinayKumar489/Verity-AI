"""
verity/retrieval/retriever.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
C3 – Evidence Retrieval Module.

Retrieves authoritative government-document passages for extracted and
classified claims using B5 dense embeddings and the B6 FAISS vector store.

Design principles
-----------------
- **Separation of concerns**: Uses B5 ``EmbeddingModel`` solely for vectorization
  and B6 ``VectorStore`` solely for ANN search.
- **Strict provenance**: Every retrieved passage is encapsulated in a frozen
  :class:`EvidenceResult` carrying complete chunk metadata, document source IDs,
  publication dates, authority tiers, and page boundaries.
- **Category-aware query formulation**: Formulates search queries leveraging
  scheme context and claim text without inventing facts or altering claim intent.
- **Safe post-retrieval filtering**: Supports filtering by scheme, source ID,
  authority tier, and version label without mutating index data.
- **Batch isolation**: Batch retrieval associates evidence strictly with the
  originating claim ID, preventing cross-claim contamination.

Public API
----------
  EvidenceResult          – Immutable dataclass for retrieved evidence with provenance.
  EvidenceFilter          – Structured criteria for post-retrieval filtering.
  RetrievalQueryBuilder   – Query-building engine.
  EvidenceRetriever       – Orchestrates embedding, vector search, and filtering.
  retrieve_evidence()     – High-level function to retrieve evidence for a single claim.
  retrieve_evidence_batch() – Retrieve evidence for multiple claims in batch.
  get_evidence_retriever()– Process-level factory/singleton.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

from verity.claims.classifier import ClaimClassification
from verity.claims.extractor import ExtractedClaim
from verity.retrieval.vector_store import VectorSearchResult, VectorStore
from verity.schemas import Claim

if TYPE_CHECKING:
    from verity.ingestion.embedder import EmbeddingModel

logger = logging.getLogger(__name__)


# ── Evidence Result Structure ─────────────────────────────────────────────────

@dataclass(frozen=True)
class EvidenceResult:
    """
    Immutable representation of retrieved evidence with complete provenance.

    Attributes
    ----------
    evidence_id     : Deterministic ID pairing claim and evidence chunk.
    claim_id        : ID of the claim this evidence was retrieved for.
    chunk_id        : ID of the underlying document chunk.
    evidence_text   : Cleaned text passage from the document.
    similarity_score: Cosine similarity score from dense search.
    source_id       : Unique document identifier from sources.csv (or None).
    scheme          : Government scheme name (or None).
    doc_title       : Human-readable document title (or None).
    source_url      : Canonical document URL (or None).
    published_date  : Document publication date as ISO string (or None).
    effective_date  : Policy effective date as ISO string (or None).
    version_label   : Version string (or None).
    authority_tier  : Integer tier 1-3 (or None).
    start_page      : Starting page number in the original document.
    end_page        : Ending page number in the original document.
    source_file     : Path to the raw document file.
    metadata        : Complete chunk and source metadata dictionary.
    """

    evidence_id: str
    claim_id: str
    chunk_id: str
    evidence_text: str
    similarity_score: float
    source_id: str | None
    scheme: str | None
    doc_title: str | None
    source_url: str | None
    published_date: str | None
    effective_date: str | None
    version_label: str | None
    authority_tier: int | None
    start_page: int
    end_page: int
    source_file: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_search_result(
        cls,
        claim_id: str,
        result: VectorSearchResult,
    ) -> "EvidenceResult":
        """Construct an EvidenceResult from a VectorSearchResult."""
        meta = result.metadata or {}
        evidence_id = f"ev-{claim_id}-{result.chunk_id}"
        return cls(
            evidence_id=evidence_id,
            claim_id=claim_id,
            chunk_id=result.chunk_id,
            evidence_text=result.text,
            similarity_score=float(result.score),
            source_id=meta.get("source_id"),
            scheme=meta.get("scheme"),
            doc_title=meta.get("doc_title"),
            source_url=meta.get("source_url"),
            published_date=meta.get("published_date"),
            effective_date=meta.get("effective_date"),
            version_label=meta.get("version_label"),
            authority_tier=meta.get("authority_tier"),
            start_page=result.start_page,
            end_page=result.end_page,
            source_file=result.source_file,
            metadata=dict(meta),
        )


# ── Filtering Criteria ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EvidenceFilter:
    """
    Structured criteria for post-retrieval filtering.

    Attributes
    ----------
    scheme         : Filter by scheme name (case-insensitive).
    source_id      : Filter by source document ID (case-insensitive).
    authority_tier : Filter by authority tier (e.g. 1).
    version_label  : Filter by version label string (case-insensitive).
    """

    scheme: str | None = None
    source_id: str | None = None
    authority_tier: int | None = None
    version_label: str | None = None

    def matches(self, metadata: dict[str, Any]) -> bool:
        """Check if metadata dictionary satisfies all specified filter criteria."""
        if self.scheme is not None:
            val = metadata.get("scheme")
            if not val or str(val).strip().lower() != self.scheme.strip().lower():
                return False

        if self.source_id is not None:
            val = metadata.get("source_id")
            if not val or str(val).strip().lower() != self.source_id.strip().lower():
                return False

        if self.authority_tier is not None:
            val = metadata.get("authority_tier")
            if val is None:
                return False
            try:
                if int(val) != self.authority_tier:
                    return False
            except (ValueError, TypeError):
                return False

        if self.version_label is not None:
            val = metadata.get("version_label")
            if not val or str(val).strip().lower() != self.version_label.strip().lower():
                return False

        return True


# ── Query Building ────────────────────────────────────────────────────────────

class RetrievalQueryBuilder:
    """Builds search query strings from claim content and optional contextual cues."""

    def build(
        self,
        claim: ExtractedClaim | ClaimClassification | Claim | str,
        scheme: str | None = None,
    ) -> str:
        """
        Formulate a dense search query string.

        Note: Does NOT prepend 'query: ' because B5 embed_query() already applies it.
        """
        claim_text = self._extract_text(claim).strip()
        if not claim_text:
            raise ValueError("Claim text cannot be empty.")

        # If scheme is explicitly provided and not present in claim text, prepend it
        if scheme and scheme.strip():
            clean_scheme = scheme.strip()
            if clean_scheme.lower() not in claim_text.lower():
                return f"{clean_scheme}: {claim_text}"

        return claim_text

    @staticmethod
    def _extract_text(claim: ExtractedClaim | ClaimClassification | Claim | str) -> str:
        if isinstance(claim, ExtractedClaim):
            return claim.claim_text
        if isinstance(claim, ClaimClassification):
            return claim.claim_text
        if isinstance(claim, Claim):
            return claim.text
        if isinstance(claim, str):
            return claim
        raise TypeError(f"Unsupported claim type for query building: {type(claim).__name__}")


# ── Evidence Retriever ────────────────────────────────────────────────────────

class EvidenceRetriever:
    """
    Orchestrates embedding and FAISS vector store search for evidence retrieval.

    Parameters
    ----------
    vector_store  : Optional VectorStore instance.
    embedder      : Optional EmbeddingModel instance.
    query_builder : Optional RetrievalQueryBuilder instance.
    default_top_k : Default number of evidence passages to retrieve per claim.
    """

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        embedder: EmbeddingModel | None = None,
        query_builder: RetrievalQueryBuilder | None = None,
        default_top_k: int = 5,
    ) -> None:
        self._vector_store = vector_store
        self._embedder = embedder
        self._query_builder = query_builder or RetrievalQueryBuilder()
        self.default_top_k = default_top_k

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            from verity.retrieval.vector_store import get_vector_store
            self._vector_store = get_vector_store()
        return self._vector_store

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from verity.ingestion.embedder import get_embedding_model
            self._embedder = get_embedding_model()
        return self._embedder

    @property
    def query_builder(self) -> RetrievalQueryBuilder:
        return self._query_builder

    @staticmethod
    def _extract_id_and_text(claim: ExtractedClaim | ClaimClassification | Claim | str) -> tuple[str, str]:
        if isinstance(claim, ExtractedClaim):
            return claim.claim_id, claim.claim_text
        if isinstance(claim, ClaimClassification):
            return claim.claim_id, claim.claim_text
        if isinstance(claim, Claim):
            return claim.id, claim.text
        if isinstance(claim, str):
            text = claim.strip()
            return f"claim-str-{hash(text) & 0xFFFFFFF}", text
        raise TypeError(f"Unsupported claim type: {type(claim).__name__}")

    def retrieve_evidence(
        self,
        claim: ExtractedClaim | ClaimClassification | Claim | str,
        top_k: int | None = None,
        filters: EvidenceFilter | dict[str, Any] | None = None,
        scheme: str | None = None,
    ) -> list[EvidenceResult]:
        """
        Retrieve relevant evidence passages for a single claim.

        Parameters
        ----------
        claim   : Claim to verify (ExtractedClaim, ClaimClassification, Claim, or str).
        top_k   : Number of passages to return (defaults to self.default_top_k).
        filters : Optional filter criteria (EvidenceFilter or dict).
        scheme  : Optional scheme name to contextualize the query.

        Returns
        -------
        list[EvidenceResult] : Ranked evidence results in descending similarity order.
        """
        k = top_k if top_k is not None else self.default_top_k
        if k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {k}")

        claim_id, claim_text = self._extract_id_and_text(claim)
        if not claim_text.strip():
            raise ValueError("Claim text cannot be empty or whitespace-only.")

        # 1. Build query string
        query = self.query_builder.build(claim, scheme=scheme)

        # 2. Validate embedding model compatibility with FAISS index
        manifest_model = getattr(self.vector_store, "manifest_embedding_model", None)
        embedder_model = getattr(self.embedder, "model_name", None)
        if manifest_model and embedder_model and manifest_model != embedder_model:
            from verity.retrieval.vector_store import VectorStoreError
            raise VectorStoreError(
                f"Embedding model mismatch: FAISS index was built with '{manifest_model}', "
                f"but EvidenceRetriever embedder is '{embedder_model}'. "
                f"Incompatible embedding models cannot be queried against this index."
            )

        # 3. Embed query
        query_vec = self.embedder.embed_query(query)

        # 4. Handle empty store
        if self.vector_store.size == 0:
            logger.debug("VectorStore is empty; returning 0 evidence results.")
            return []

        # 5. Search FAISS index
        active_filter: EvidenceFilter | None = None
        if isinstance(filters, EvidenceFilter):
            active_filter = filters
        elif isinstance(filters, dict):
            active_filter = EvidenceFilter(**filters)

        # If filtering, expand candidate pool to ensure top_k filtered items are found
        if active_filter is not None:
            fetch_k = min(self.vector_store.size, max(k * 4, 20))
            raw_matches = self.vector_store.search(query_vec, top_k=fetch_k)
            filtered_matches = [m for m in raw_matches if active_filter.matches(m.metadata or {})]
            candidates = filtered_matches[:k]
        else:
            candidates = self.vector_store.search(query_vec, top_k=k)

        # 5. Convert to EvidenceResult instances preserving provenance
        evidence_list = [
            EvidenceResult.from_search_result(claim_id=claim_id, result=match)
            for match in candidates
        ]

        logger.debug("Retrieved %d evidence passage(s) for claim '%s'.", len(evidence_list), claim_id)
        return evidence_list

    def retrieve_evidence_batch(
        self,
        claims: Sequence[ExtractedClaim | ClaimClassification | Claim | str],
        top_k: int | None = None,
        filters: EvidenceFilter | dict[str, Any] | None = None,
        scheme: str | None = None,
    ) -> dict[str, list[EvidenceResult]]:
        """
        Retrieve evidence for a batch of claims preserving input order and claim mapping.

        Parameters
        ----------
        claims  : Sequence of claims.
        top_k   : Passages per claim.
        filters : Optional filter criteria applied across batch.
        scheme  : Optional scheme context.

        Returns
        -------
        dict[str, list[EvidenceResult]] : Mapping of claim_id -> list of EvidenceResult.
        """
        results: dict[str, list[EvidenceResult]] = {}
        for claim in claims:
            claim_id, _ = self._extract_id_and_text(claim)
            evidence = self.retrieve_evidence(
                claim=claim,
                top_k=top_k,
                filters=filters,
                scheme=scheme,
            )
            results[claim_id] = evidence
        return results


# ── Functional Entry Points ───────────────────────────────────────────────────

_default_retriever: EvidenceRetriever | None = None


def get_evidence_retriever() -> EvidenceRetriever:
    """Return process-level singleton EvidenceRetriever."""
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = EvidenceRetriever()
    return _default_retriever


def retrieve_evidence(
    claim: ExtractedClaim | ClaimClassification | Claim | str,
    top_k: int | None = None,
    filters: EvidenceFilter | dict[str, Any] | None = None,
    scheme: str | None = None,
    retriever: EvidenceRetriever | None = None,
) -> list[EvidenceResult]:
    """Retrieve evidence for a single claim using default or provided retriever."""
    r = retriever or get_evidence_retriever()
    return r.retrieve_evidence(claim=claim, top_k=top_k, filters=filters, scheme=scheme)


def retrieve_evidence_batch(
    claims: Sequence[ExtractedClaim | ClaimClassification | Claim | str],
    top_k: int | None = None,
    filters: EvidenceFilter | dict[str, Any] | None = None,
    scheme: str | None = None,
    retriever: EvidenceRetriever | None = None,
) -> dict[str, list[EvidenceResult]]:
    """Retrieve evidence for multiple claims in batch."""
    r = retriever or get_evidence_retriever()
    return r.retrieve_evidence_batch(claims=claims, top_k=top_k, filters=filters, scheme=scheme)
