"""
verity/search/external_retriever.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
External Evidence Discovery and Retrieval Orchestrator.

Integrates Tavily search, source validation, document acquisition, and the B1–B6
ingestion pipeline to discover and retrieve authoritative government evidence when
local evidence is absent or insufficient.
"""
from __future__ import annotations

import logging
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

    @property
    def embedder(self) -> EmbeddingModel:
        if self._embedder is None:
            self._embedder = get_embedding_model()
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

        # 4. Safe Original Document Acquisition
        acquired_docs: list[AcquiredDocument] = []
        for candidate in valid_candidates[:self.max_external_docs]:
            doc = self.document_acquirer.acquire_document(candidate, scheme=scheme or "Government Scheme")
            if doc.status == AcquisitionStatus.ACQUIRED:
                acquired_docs.append(doc)
            else:
                summary.warnings.append(f"Could not acquire document from {candidate.url}: {doc.error_message}")

        summary.acquired_count = len(acquired_docs)
        if not acquired_docs:
            summary.status = "ACQUISITION_FAILED"
            summary.warnings.append("Validated candidates were found, but downloading/parsing original documents failed.")
            return [], summary

        # 5. Ingestion Pipeline (B1 -> B2 -> B3 -> B4 -> B5)
        all_external_chunks: list[Chunk] = []

        for adoc in acquired_docs:
            from pathlib import Path
            loaded_doc = LoadedDocument(file_path=Path(adoc.url), file_type=adoc.file_type, pages=adoc.pages)
            cleaned_doc = clean_document(loaded_doc)
            doc_chunks = chunk_document(cleaned_doc, chunk_size=512, chunk_overlap=64)

            # Synthesize official metadata
            pub_date = _parse_date(adoc.retrieved_at[:10], "published_date", adoc.source_id) if adoc.retrieved_at else None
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
                downloaded_date=pub_date,
                file_path=adoc.url,
                authority_tier=self.source_validator.determine_authority_tier(adoc.domain),
                notes=f"Externally acquired via Tavily Search on {adoc.retrieved_at}",
            )

            enriched = enrich_chunks(doc_chunks, src_meta)

            # Explicitly mark chunk metadata as external
            for c in enriched:
                c.metadata["is_external"] = True
                c.metadata["external_url"] = adoc.url
                c.metadata["content_sha256"] = adoc.content_sha256
            all_external_chunks.extend(enriched)

        if not all_external_chunks:
            summary.status = "CHUNKING_FAILED"
            summary.warnings.append("Acquired documents produced 0 valid chunks.")
            return [], summary

        # 6. Dense Embedding and Retrieval against External Chunks
        try:
            results_with_vecs = self.embedder.embed_chunks(all_external_chunks)
            query_vec = self.embedder.embed_query(claim_text)
        except Exception as embed_exc:
            summary.status = "EMBEDDING_ERROR"
            summary.warnings.append(f"Failed to compute embeddings for acquired documents: {embed_exc}")
            logger.error("External passage embedding failed: %s", embed_exc)
            return [], summary

        # Temporary in-memory VectorStore to rank external chunks
        temp_store = VectorStore(dimension=self.embedder.embedding_dim or 384)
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

