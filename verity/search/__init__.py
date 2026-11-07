"""
verity/search
~~~~~~~~~~~~~
Tavily Search API integration and external government evidence discovery.
"""
from __future__ import annotations

from verity.search.document_acquirer import DocumentAcquirer, DocumentAcquisitionError
from verity.search.external_retriever import ExternalEvidenceRetriever
from verity.search.query_builder import SearchQueryBuilder
from verity.search.schemas import (
    AcquiredDocument,
    AcquisitionStatus,
    ExternalSearchSummary,
    SourceCandidate,
    SourceValidationStatus,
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
    TavilyResponseError,
    mask_api_key,
)

__all__ = [
    "TavilyClient",
    "TavilyError",
    "TavilyNotConfiguredError",
    "TavilyAuthError",
    "TavilyRateLimitError",
    "TavilyConnectionError",
    "TavilyResponseError",
    "TavilySearchResult",
    "SourceValidationStatus",
    "SourceCandidate",
    "AcquisitionStatus",
    "AcquiredDocument",
    "ExternalSearchSummary",
    "SearchQueryBuilder",
    "ExternalSourceValidator",
    "DocumentAcquirer",
    "DocumentAcquisitionError",
    "ExternalEvidenceRetriever",
]

