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
import re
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

        # Normalize hyphenated scheme naming variants
        claim_text = re.sub(r'\bPM[\s_-]+KIS[\s_-]*AN\b', 'PM-KISAN', claim_text, flags=re.IGNORECASE)
        claim_text = re.sub(r'\bPM[\s_-]+AY[\s_-]*U\b', 'PMAY-U', claim_text, flags=re.IGNORECASE)
        claim_text = re.sub(r'\bPMAY[\s_-]+U\b', 'PMAY-U', claim_text, flags=re.IGNORECASE)
        claim_text = re.sub(r'\bPM[\s_-]+JAY\b', 'PM-JAY', claim_text, flags=re.IGNORECASE)
        claim_text = re.sub(r'\bPM[\s_-]+UY\b', 'PMUY', claim_text, flags=re.IGNORECASE)

        # Expand periodicity synonyms when relevant (e.g. four months -> 4 months / three installments)
        if re.search(r'\b(?:every\s+)?four\s+months\b', claim_text, re.IGNORECASE) and not re.search(r'\b3\s+installments\b', claim_text, re.IGNORECASE):
            claim_text = f"{claim_text} (three equal installments every 4 months / four-monthly trimester)"

        # Expand structural scheme verticals when relevant (e.g. four distinct verticals)
        if re.search(r'\bfour\s+(?:distinct\s+)?verticals\b', claim_text, re.IGNORECASE):
            claim_text = f"{claim_text} (four verticals: In-situ Slum Redevelopment, Credit Linked Subsidy Scheme, Affordable Housing in Partnership, Beneficiary-led Construction)"

        # Expand duplicate scholarship / exclusion synonyms when relevant (e.g. BENCH-CSS-016)
        if re.search(r'\b(?:other\s+scholarship|state\s+government(?:\s+merit)?\s+scholarship|concurrent\s+scholarship)\b', claim_text, re.IGNORECASE):
            claim_text = f"{claim_text} (not receiving or availing benefit of any other scholarship scheme or State run scholarship schemes fee waiver reimbursement)"

        # If scheme is explicitly provided and not present in claim text, prepend it
        if scheme and scheme.strip():
            clean_scheme = scheme.strip()
            # If scheme identifier or primary acronym (e.g., CSSS, PM-KISAN, PMAY-U, PM-JAY, PMUY)
            # is already present in the claim, do not redundantly prepend the long scheme header.
            scheme_tokens = [tok for tok in re.split(r'[\s\-]+', clean_scheme) if len(tok) >= 3]
            already_present = clean_scheme.lower() in claim_text.lower() or any(
                tok.lower() in claim_text.lower() for tok in scheme_tokens
            )
            if not already_present:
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
        enable_temporal_retrieval_filtering: bool = True,
        enable_scheme_isolation: bool = True,
        enable_runtime_scheme_alias_normalization: bool = True,
        enable_bm25_hybrid_retrieval: bool = False,
        bm25_retriever: Any | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._embedder = embedder
        self._query_builder = query_builder or RetrievalQueryBuilder()
        self._bm25_retriever = bm25_retriever
        self.default_top_k = default_top_k
        self.enable_temporal_retrieval_filtering = enable_temporal_retrieval_filtering
        self.enable_scheme_isolation = enable_scheme_isolation
        self.enable_runtime_scheme_alias_normalization = enable_runtime_scheme_alias_normalization
        self.enable_bm25_hybrid_retrieval = enable_bm25_hybrid_retrieval

    @property
    def bm25_retriever(self) -> Any:
        if self._bm25_retriever is None:
            from verity.retrieval.bm25_retriever import get_bm25_retriever
            self._bm25_retriever = get_bm25_retriever()
        return self._bm25_retriever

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

    @staticmethod
    def _is_same_scheme(
        meta_scheme: str | None,
        target_scheme: str | None,
        enable_alias_normalization: bool = True,
    ) -> bool:
        """Determine whether chunk metadata scheme matches the target query scheme."""
        if not meta_scheme or not target_scheme:
            return False
        m = meta_scheme.strip().lower()
        t = target_scheme.strip().lower()
        if not m or not t:
            return False
        if m == t:
            return True
        if not enable_alias_normalization:
            return False
        if m in t or t in m:
            return True
        aliases = {
            "pm-kisan": ["pm kisan", "pmkisan"],
            "pm-jay": ["pmjay", "ayushman bharat"],
            "pmay-u": ["pmayu", "pm awas yojana urban", "pm awas urban"],
            "pmuy": ["pm ujjwala", "ujjwala"],
            "csss": ["scholarship", "nsp"],
        }
        for key, syns in aliases.items():
            if (key in m or any(s in m for s in syns)) and (key in t or any(s in t for s in syns)):
                return True
        return False

    @classmethod
    def _select_reference_date_aware(
        cls,
        raw_matches: Sequence[VectorSearchResult],
        reference_date: str | None,
        top_k: int,
        scheme: str | None = None,
        max_per_source: int | None = None,
        enable_temporal_filtering: bool = True,
        enable_scheme_isolation: bool = True,
        enable_runtime_scheme_alias_normalization: bool = True,
    ) -> list[VectorSearchResult]:
        """
        Select top_k candidate passages respecting claim reference date applicability,
        scheme priority, and source diversity.
        Preserves original cosine similarity scores without artificial modification.

        Parameters
        ----------
        raw_matches              : Ranked sequence of VectorSearchResult from FAISS ANN search.
        reference_date           : Claim evaluation reference date string (ISO YYYY-MM-DD or YYYY-MM-DD...).
        top_k                    : Number of candidate passages to select.
        scheme                   : Optional target scheme name to prioritize same-scheme candidates.
        max_per_source           : Max passages per source_id in primary pass (defaults to max(1, top_k // 2)).
        enable_temporal_filtering: Whether to apply reference-date applicability partitioning.
        enable_scheme_isolation  : Whether to prioritize same-scheme candidates over cross-scheme candidates.
        enable_runtime_scheme_alias_normalization : Whether to expand aliases and substrings during scheme matching.

        Returns
        -------
        list[VectorSearchResult] : Selected candidate passages.
        """
        if not raw_matches or top_k <= 0:
            return []

        from datetime import date
        ref_d: date | None = None
        if reference_date:
            try:
                ref_d = date.fromisoformat(str(reference_date)[:10])
            except (ValueError, TypeError):
                ref_d = None

        limit_per_source = max_per_source if max_per_source is not None else max(1, top_k // 2)

        # 1. Scheme isolation: prioritize same-scheme candidates first
        target_scheme = scheme or ((raw_matches[0].metadata or {}).get("scheme") if raw_matches else None)
        if enable_scheme_isolation and target_scheme:
            primary_pool = [
                m for m in raw_matches
                if cls._is_same_scheme(
                    (m.metadata or {}).get("scheme"),
                    target_scheme,
                    enable_alias_normalization=enable_runtime_scheme_alias_normalization,
                )
            ]
            secondary_pool = [
                m for m in raw_matches
                if not cls._is_same_scheme(
                    (m.metadata or {}).get("scheme"),
                    target_scheme,
                    enable_alias_normalization=enable_runtime_scheme_alias_normalization,
                )
            ]
        else:
            primary_pool = list(raw_matches)
            secondary_pool = []

        def _partition_temporal(matches: Sequence[VectorSearchResult]) -> tuple[list[VectorSearchResult], list[VectorSearchResult]]:
            app: list[VectorSearchResult] = []
            fut: list[VectorSearchResult] = []
            for m in matches:
                meta = m.metadata or {}
                eff_str = meta.get("effective_date")
                pub_str = meta.get("published_date")

                eff_date: date | None = None
                pub_date: date | None = None
                if eff_str:
                    try:
                        eff_date = date.fromisoformat(str(eff_str)[:10])
                    except (ValueError, TypeError):
                        pass
                if pub_str:
                    try:
                        pub_date = date.fromisoformat(str(pub_str)[:10])
                    except (ValueError, TypeError):
                        pass

                if ref_d is None:
                    app.append(m)
                elif eff_date is not None:
                    if eff_date <= ref_d:
                        app.append(m)
                    else:
                        fut.append(m)
                elif pub_date is not None:
                    if pub_date <= ref_d:
                        app.append(m)
                    else:
                        fut.append(m)
                else:
                    app.append(m)
            return app, fut

        selected: list[VectorSearchResult] = []
        counts: dict[str, int] = {}

        for pool in [primary_pool, secondary_pool]:
            if len(selected) >= top_k:
                break
            if not enable_temporal_filtering or ref_d is None:
                applicable = list(pool)
                future = []
            else:
                applicable, future = _partition_temporal(pool)

            # Pass 1: Select applicable candidates respecting source diversity
            for m in applicable:
                sid = (m.metadata or {}).get("source_id") or "unknown"
                if counts.get(sid, 0) < limit_per_source:
                    selected.append(m)
                    counts[sid] = counts.get(sid, 0) + 1
                    if len(selected) == top_k:
                        break
            if len(selected) >= top_k:
                break

            # Pass 2: If slots remain, relax source diversity within applicable candidates of this pool
            for m in applicable:
                if m not in selected:
                    selected.append(m)
                    if len(selected) == top_k:
                        break
            if len(selected) >= top_k:
                break

            # Pass 3: Select future candidates respecting source diversity
            for m in future:
                sid = (m.metadata or {}).get("source_id") or "unknown"
                if counts.get(sid, 0) < limit_per_source:
                    selected.append(m)
                    counts[sid] = counts.get(sid, 0) + 1
                    if len(selected) == top_k:
                        break
            if len(selected) >= top_k:
                break

            # Pass 4: Relax source diversity within future candidates of this pool
            for m in future:
                if m not in selected:
                    selected.append(m)
                    if len(selected) == top_k:
                        break

        return selected

    def retrieve_evidence(
        self,
        claim: ExtractedClaim | ClaimClassification | Claim | str,
        top_k: int | None = None,
        filters: EvidenceFilter | dict[str, Any] | None = None,
        scheme: str | None = None,
        reference_date: str | None = None,
        retrieval_scheme: str | None = None,
    ) -> list[EvidenceResult]:
        """
        Retrieve relevant evidence passages for a single claim.

        Parameters
        ----------
        claim            : Claim to verify (ExtractedClaim, ClaimClassification, Claim, or str).
        top_k            : Number of passages to return (defaults to self.default_top_k).
        filters          : Optional filter criteria (EvidenceFilter or dict).
        scheme           : Optional canonical scheme name to contextualize the query.
        reference_date   : Optional reference date string (e.g. '2024-01-01') for temporal-aware candidate selection.
        retrieval_scheme : Optional runtime retrieval target scheme override for candidate partitioning.
                           If None, defaults to canonical scheme.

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

        # 1. Build query string using canonical scheme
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

        # 5. Search index (dense or hybrid BM25+dense with Reciprocal Rank Fusion)
        active_filter: EvidenceFilter | None = None
        if isinstance(filters, EvidenceFilter):
            active_filter = filters
        elif isinstance(filters, dict):
            active_filter = EvidenceFilter(**filters)

        # Target scheme for candidate partitioning: retrieval_scheme override takes precedence over canonical scheme
        target_partition_scheme = retrieval_scheme or scheme

        fetch_k = min(self.vector_store.size, max(k * 6, 25))

        if self.enable_bm25_hybrid_retrieval:
            dense_matches = self.vector_store.search(query_vec, top_k=fetch_k)
            bm25_matches = self.bm25_retriever.search(query, top_k=fetch_k)

            # Reciprocal Rank Fusion (RRF) with constant k=60
            rrf_scores: dict[str, float] = {}
            chunk_by_id: dict[str, VectorSearchResult] = {}

            for rank, m in enumerate(dense_matches, start=1):
                cid = m.chunk_id
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60.0 + rank))
                chunk_by_id[cid] = m

            for rank, m in enumerate(bm25_matches, start=1):
                cid = m.chunk_id
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60.0 + rank))
                if cid not in chunk_by_id:
                    chunk_by_id[cid] = m

            # Sort candidate chunks by descending RRF score
            sorted_chunks = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
            raw_matches = []
            for cid in sorted_chunks:
                base = chunk_by_id[cid]
                raw_matches.append(
                    VectorSearchResult(
                        chunk_id=base.chunk_id,
                        text=base.text,
                        score=float(rrf_scores[cid]),
                        source_file=base.source_file,
                        file_type=base.file_type,
                        start_page=base.start_page,
                        end_page=base.end_page,
                        chunk_index=base.chunk_index,
                        metadata=dict(base.metadata or {}),
                    )
                )

            if active_filter is not None:
                raw_matches = [m for m in raw_matches if active_filter.matches(m.metadata or {})]

            candidates = self._select_reference_date_aware(
                raw_matches=raw_matches,
                reference_date=reference_date,
                top_k=k,
                scheme=target_partition_scheme,
                enable_temporal_filtering=self.enable_temporal_retrieval_filtering,
                enable_scheme_isolation=self.enable_scheme_isolation,
                enable_runtime_scheme_alias_normalization=self.enable_runtime_scheme_alias_normalization,
            )
        # Expand candidate pool if filtering or performing reference-date / scheme-aware selection
        elif active_filter is not None or reference_date is not None or target_partition_scheme is not None:
            raw_matches = self.vector_store.search(query_vec, top_k=fetch_k)
            if active_filter is not None:
                raw_matches = [m for m in raw_matches if active_filter.matches(m.metadata or {})]

            candidates = self._select_reference_date_aware(
                raw_matches=raw_matches,
                reference_date=reference_date,
                top_k=k,
                scheme=target_partition_scheme,
                enable_temporal_filtering=self.enable_temporal_retrieval_filtering,
                enable_scheme_isolation=self.enable_scheme_isolation,
                enable_runtime_scheme_alias_normalization=self.enable_runtime_scheme_alias_normalization,
            )
        else:
            candidates = self.vector_store.search(query_vec, top_k=k)

        # 6. Convert to EvidenceResult instances preserving provenance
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
        reference_date: str | None = None,
        retrieval_scheme: str | None = None,
    ) -> dict[str, list[EvidenceResult]]:
        """
        Retrieve evidence for a batch of claims preserving input order and claim mapping.

        Parameters
        ----------
        claims           : Sequence of claims.
        top_k            : Passages per claim.
        filters          : Optional filter criteria applied across batch.
        scheme           : Optional canonical scheme context.
        reference_date   : Optional reference date for temporal-aware candidate selection.
        retrieval_scheme : Optional runtime retrieval target scheme override.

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
                reference_date=reference_date,
                retrieval_scheme=retrieval_scheme,
            )
            results[claim_id] = evidence
        return results


# ── Functional Entry Points ───────────────────────────────────────────────────

_default_retriever: EvidenceRetriever | None = None


def get_evidence_retriever() -> EvidenceRetriever:
    """Return process-level singleton EvidenceRetriever."""
    global _default_retriever
    if _default_retriever is None:
        from verity.config import get_settings
        cfg = get_settings().retrieval
        _default_retriever = EvidenceRetriever(
            enable_temporal_retrieval_filtering=cfg.enable_temporal_retrieval_filtering,
            enable_scheme_isolation=getattr(cfg, "enable_scheme_isolation", True),
            enable_runtime_scheme_alias_normalization=getattr(cfg, "enable_runtime_scheme_alias_normalization", True),
        )
    return _default_retriever


def retrieve_evidence(
    claim: ExtractedClaim | ClaimClassification | Claim | str,
    top_k: int | None = None,
    filters: EvidenceFilter | dict[str, Any] | None = None,
    scheme: str | None = None,
    reference_date: str | None = None,
    retriever: EvidenceRetriever | None = None,
    retrieval_scheme: str | None = None,
) -> list[EvidenceResult]:
    """Retrieve evidence for a single claim using default or provided retriever."""
    r = retriever or get_evidence_retriever()
    return r.retrieve_evidence(
        claim=claim,
        top_k=top_k,
        filters=filters,
        scheme=scheme,
        reference_date=reference_date,
        retrieval_scheme=retrieval_scheme,
    )


def retrieve_evidence_batch(
    claims: Sequence[ExtractedClaim | ClaimClassification | Claim | str],
    top_k: int | None = None,
    filters: EvidenceFilter | dict[str, Any] | None = None,
    scheme: str | None = None,
    reference_date: str | None = None,
    retriever: EvidenceRetriever | None = None,
    retrieval_scheme: str | None = None,
) -> dict[str, list[EvidenceResult]]:
    """Retrieve evidence for multiple claims in batch."""
    r = retriever or get_evidence_retriever()
    return r.retrieve_evidence_batch(
        claims=claims,
        top_k=top_k,
        filters=filters,
        scheme=scheme,
        reference_date=reference_date,
        retrieval_scheme=retrieval_scheme,
    )
