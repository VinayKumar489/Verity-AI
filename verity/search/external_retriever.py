"""
verity/search/external_retriever.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
External Evidence Discovery and Retrieval Orchestrator.

Integrates Tavily search, source validation, document acquisition, and the B1–B6
ingestion pipeline to discover and retrieve authoritative government evidence when
local evidence is absent or insufficient.

Enforces embedding model consistency with local FAISS index (using the identical
multilingual E5 model and passage/query prefix conventions).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from verity.claims.extractor import ExtractedClaim
from verity.config import get_settings
from verity.ingestion.chunker import Chunk, chunk_document
from verity.ingestion.cleaner import clean_document
from verity.ingestion.embedder import EmbeddingModel, EmbeddingResult, get_embedding_model
from verity.ingestion.loader import LoadedDocument
from verity.ingestion.metadata import SourceMetadata, _parse_date, enrich_chunks
from verity.retrieval.retriever import EvidenceResult
from verity.retrieval.vector_store import VectorStore
from verity.search.document_acquirer import DocumentAcquirer
from verity.search.query_builder import SearchQueryBuilder
from verity.search.schemas import (
    AcquiredDocument,
    AcquisitionStatus,
    ExternalSearchSummary,
    SourceCandidate,
    TavilySearchResult,
)
from verity.search.source_validator import ExternalSourceValidator
from verity.search.tavily_client import (
    TavilyAuthError,
    TavilyClient,
    TavilyConnectionError,
    TavilyError,
    TavilyNotConfiguredError,
    TavilyRateLimitError,
)

logger = logging.getLogger(__name__)


class IncompatibleEmbeddingModelError(Exception):
    """Raised when external retriever is configured with an embedding model incompatible with the local corpus."""


class ExternalEvidenceRetriever:
    """
    Coordinates external search fallback and document ingestion for a claim.

    Parameters
    ----------
    tavily_client     : Tavily API client instance.
    query_builder     : SearchQueryBuilder instance.
    source_validator  : ExternalSourceValidator instance.
    document_acquirer : DocumentAcquirer instance.
    embedder          : EmbeddingModel instance for passage vectorization.
    max_external_docs : Maximum number of candidate documents to acquire per search (default 2).
    """

    def __init__(
        self,
        tavily_client: Optional[TavilyClient] = None,
        query_builder: Optional[SearchQueryBuilder] = None,
        source_validator: Optional[ExternalSourceValidator] = None,
        document_acquirer: Optional[DocumentAcquirer] = None,
        embedder: Optional[EmbeddingModel] = None,
        max_external_docs: int = 2,
    ) -> None:
        self.tavily_client = tavily_client or TavilyClient()
        self.query_builder = query_builder or SearchQueryBuilder()
        self.source_validator = source_validator or ExternalSourceValidator()
        self.document_acquirer = document_acquirer or DocumentAcquirer()
        self._embedder = embedder
        self.max_external_docs = max(1, max_external_docs)

        # Validate embedder compatibility on initialization if explicitly injected
        if embedder is not None:
            self._validate_embedder_compatibility(embedder)

    def _validate_embedder_compatibility(self, model: Any) -> None:
        """Ensure external embedder exactly matches the local vector store embedding configuration."""
        settings = get_settings()
        expected_model = settings.embedding.model_name
        model_name = getattr(model, "model_name", None)
        if model_name is not None and model_name != expected_model:
            raise IncompatibleEmbeddingModelError(
                f"External retriever embedding model ({model_name!r}) differs from local "
                f"corpus model ({expected_model!r}). Models must be identical to share vector space."
            )
        normalize = getattr(model, "normalize_embeddings", None)
        if normalize is not None and not normalize:
            raise IncompatibleEmbeddingModelError(
                "Embedding model must have normalize_embeddings=True to preserve cosine similarity reduction."
            )

    @property
    def embedder(self) -> EmbeddingModel:
        if self._embedder is None:
            self._embedder = get_embedding_model()
            self._validate_embedder_compatibility(self._embedder)
        return self._embedder

    def discover_and_retrieve(
        self,
        claim: ExtractedClaim | str,
        scheme: Optional[str] = None,
        category: Optional[str] = None,
        reference_date: Optional[str] = None,
        top_k: int = 3,
    ) -> tuple[list[EvidenceResult], ExternalSearchSummary]:
        """
        Execute external discovery workflow for a claim.

        Parameters
        ----------
        claim          : Claim to verify (ExtractedClaim or string).
        scheme         : Canonical government scheme name.
        category       : Claim category string.
        reference_date : Reference date for temporal context.
        top_k          : Number of external passages to return.

        Returns
        -------
        tuple[list[EvidenceResult], ExternalSearchSummary]
        """
        claim_text = claim.claim_text if isinstance(claim, ExtractedClaim) else str(claim).strip()
        claim_id = claim.claim_id if isinstance(claim, ExtractedClaim) else f"claim-{hash(claim_text) & 0xffffff:06x}"

        summary = ExternalSearchSummary(attempted=True)

        if not self.tavily_client.is_available:
            summary.status = "NOT_CONFIGURED"
            summary.warnings.append("Tavily Search API key is not configured; external search skipped.")
            logger.debug("Tavily client unavailable: %s", summary.warnings[0])
            return [], summary

        # 1. Build Query
        query_str, include_domains = self.query_builder.build_query(
            claim_text=claim_text,
            scheme=scheme,
            category=category,
            reference_date=reference_date,
        )
        summary.query_used = query_str

        # 2. Search Tavily API
        try:
            settings = get_settings()
            search_depth = getattr(settings.search, "search_depth", "advanced")
            max_results = getattr(settings.search, "max_results", 5)

            raw_results = self.tavily_client.search(
                query=query_str,
                search_depth=search_depth,
                max_results=max_results,
                include_domains=include_domains,
            )
        except TavilyNotConfiguredError as exc:
            summary.status = "NOT_CONFIGURED"
            summary.warnings.append(str(exc))
            return [], summary
        except TavilyAuthError as exc:
            summary.status = "AUTH_ERROR"
            summary.warnings.append(f"Tavily authentication failure: {exc}")
            return [], summary
        except TavilyRateLimitError as exc:
            summary.status = "RATE_LIMITED"
            summary.warnings.append(f"Tavily rate limit exceeded: {exc}")
            return [], summary
        except TavilyConnectionError as exc:
            summary.status = "CONNECTION_ERROR"
            summary.warnings.append(f"Tavily network/connection failure: {exc}")
            return [], summary
        except TavilyError as exc:
            summary.status = "API_ERROR"
            summary.warnings.append(f"Tavily API error: {exc}")
            return [], summary

        summary.candidate_count = len(raw_results)
        if not raw_results:
            summary.status = "NO_CANDIDATES_FOUND"
            logger.info("Tavily search returned 0 candidate results for query: %r", query_str)
            return [], summary

        # 3. Source Validation
        candidates = self.source_validator.validate_batch(raw_results, scheme=scheme)
        summary.candidates = candidates
        valid_candidates = [c for c in candidates if c.is_valid]
        summary.validated_count = len(valid_candidates)
        summary.rejected_count = len(candidates) - len(valid_candidates)

        if not valid_candidates:
            summary.status = "NO_VALID_GOV_SOURCES"
            summary.warnings.append(
                f"Discovered {len(raw_results)} candidate URLs, but none satisfied official government validation criteria."
            )
            logger.info("All %d candidates failed source validation.", len(candidates))
            return [], summary

        # Map candidate URL to validated SourceCandidate for provenance lookup
        cand_by_url = {c.url: c for c in valid_candidates}

        # 4. Safe Original Document Acquisition (try validated candidates until max_external_docs acquired)
        acquired_docs: list[AcquiredDocument] = []
        for candidate in valid_candidates:
            if len(acquired_docs) >= self.max_external_docs:
                break
            doc = self.document_acquirer.acquire_document(candidate, scheme=scheme or "Government Scheme")
            if doc.status == AcquisitionStatus.ACQUIRED:
                acquired_docs.append(doc)
            else:
                summary.warnings.append(f"Could not acquire document from {candidate.url}: {doc.error_message}")

        summary.acquired_count = len(acquired_docs)
        summary.acquired_documents = acquired_docs
        if not acquired_docs:
            summary.status = "ACQUISITION_FAILED"
            summary.warnings.append("Validated candidates were found, but downloading/parsing original documents failed.")
            return [], summary

        # 5. Ingestion Pipeline (B1 -> B2 -> B3 -> B4 -> B5)
        all_external_chunks: list[Chunk] = []

        for adoc in acquired_docs:
            cand = cand_by_url.get(adoc.url)
            loaded_doc = LoadedDocument(file_path=Path(adoc.url), file_type=adoc.file_type, pages=adoc.pages)
            cleaned_doc = clean_document(loaded_doc)
            doc_chunks = chunk_document(cleaned_doc, chunk_size=512, chunk_overlap=64)

            # Publication date is ONLY set if established by search metadata; NEVER inferred from retrieval date
            pub_date = None
            if cand and cand.published_date:
                pub_date = _parse_date(cand.published_date[:10], "published_date", adoc.source_id)

            downloaded_date = (
                _parse_date(adoc.retrieved_at[:10], "downloaded_date", adoc.source_id)
                if adoc.retrieved_at else None
            )

            tier = self.source_validator.determine_authority_tier(adoc.domain)

            src_meta = SourceMetadata(
                source_id=adoc.source_id,
                scheme=adoc.scheme,
                title=adoc.title,
                url=adoc.url,
                domain=adoc.domain,
                doc_type=adoc.file_type,
                published_date=pub_date,
                effective_date=None,  # NEVER infer or fabricate
                version_label="External Discovered Document",
                supersedes_source_id=None,
                downloaded_date=downloaded_date,
                file_path=adoc.url,
                authority_tier=tier,
                notes=f"Externally acquired via Tavily Search on {adoc.retrieved_at}",
            )
            # Tag metadata object as external
            object.__setattr__(src_meta, "is_external", True) if hasattr(src_meta, "__dataclass_fields__") and getattr(src_meta, "__dataclass_params__", None) and src_meta.__dataclass_params__.frozen else setattr(src_meta, "is_external", True)

            enriched = enrich_chunks(doc_chunks, src_meta)

            # Explicitly mark chunk metadata with complete provenance
            for c in enriched:
                c.metadata["is_external"] = True
                c.metadata["external_url"] = adoc.url
                c.metadata["content_sha256"] = adoc.content_sha256
                c.metadata["retrieved_at"] = adoc.retrieved_at
                c.metadata["page_count"] = adoc.page_count
                c.metadata["authority_tier"] = tier
                c.metadata["source_id"] = adoc.source_id
                c.metadata["downloaded_date"] = downloaded_date.isoformat() if downloaded_date else None
                c.metadata["published_date"] = pub_date.isoformat() if pub_date else None

            all_external_chunks.extend(enriched)

        if not all_external_chunks:
            summary.status = "CHUNKING_FAILED"
            summary.warnings.append("Acquired documents produced 0 valid chunks.")
            return [], summary

        # 6. Dense Embedding and Retrieval against External Chunks
        # Ensure model consistency is verified before encoding
        self._validate_embedder_compatibility(self.embedder)

        try:
            results_with_vecs = self.embedder.embed_chunks(all_external_chunks)
            query_vec = self.embedder.embed_query(claim_text)
        except Exception as embed_exc:
            summary.status = "EMBEDDING_ERROR"
            summary.warnings.append(f"Failed to compute embeddings for acquired documents: {embed_exc}")
            logger.error("External passage embedding failed: %s", embed_exc)
            return [], summary

        # Temporary in-memory VectorStore to rank external chunks using the identical metric space
        dim = self.embedder.embedding_dim or settings.vector_store.embedding_dimension
        temp_store = VectorStore(dimension=dim)
        temp_store.add_embeddings(results_with_vecs)
        search_hits = temp_store.search(query_vector=query_vec, top_k=top_k)

        # 7. Convert to EvidenceResult with complete provenance
        evidence_results: list[EvidenceResult] = []
        for hit in search_hits:
            ev = EvidenceResult.from_search_result(claim_id=claim_id, result=hit)
            evidence_results.append(ev)

        summary.status = "SUCCESS"
        logger.info(
            "External discovery complete: %d candidate(s), %d validated, %d acquired, %d external passage(s) retrieved.",
            len(raw_results), len(valid_candidates), len(acquired_docs), len(evidence_results)
        )
        return evidence_results, summary
