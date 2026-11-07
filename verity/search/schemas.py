"""
verity/search/schemas.py
~~~~~~~~~~~~~~~~~~~~~~~~
Data structures and enumerations for Tavily external evidence search and discovery.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# ── Search Result from Tavily API ─────────────────────────────────────────────

@dataclass(frozen=True)
class TavilySearchResult:
    """
    Direct representation of a candidate search result returned by the Tavily API.

    Note: Search snippets are NOT authoritative evidence and must not be treated as
    verified facts. They are only candidate leads for document acquisition.
    """
    title: str
    url: str
    content: str  # Search result snippet text
    score: float  # Tavily query relevance score
    published_date: Optional[str] = None
    raw_content: Optional[str] = None


# ── Source Validation Status ──────────────────────────────────────────────────

class SourceValidationStatus(str, Enum):
    """Validation classification for an externally discovered candidate source."""
    VALID = "VALID"
    UNTRUSTED_DOMAIN = "UNTRUSTED_DOMAIN"
    INVALID_URL = "INVALID_URL"
    SUSPICIOUS_EXTENSION = "SUSPICIOUS_EXTENSION"
    UNSUPPORTED_TYPE = "UNSUPPORTED_TYPE"
    LOW_AUTHORITY = "LOW_AUTHORITY"
    RELEVANCE_MISMATCH = "RELEVANCE_MISMATCH"


# ── Source Candidate Record ───────────────────────────────────────────────────

@dataclass(frozen=True)
class SourceCandidate:
    """
    Evaluated candidate source with validation status and provenance metadata.
    """
    url: str
    domain: str
    title: str
    snippet: str
    score: float
    published_date: Optional[str] = None
    status: SourceValidationStatus = SourceValidationStatus.UNTRUSTED_DOMAIN
    authority_tier: Optional[int] = None
    rejection_reason: Optional[str] = None
    is_valid: bool = False


# ── Document Acquisition Status ───────────────────────────────────────────────

class AcquisitionStatus(str, Enum):
    """Status of downloading and parsing an official source document."""
    ACQUIRED = "ACQUIRED"
    DOWNLOAD_FAILED = "DOWNLOAD_FAILED"
    SIZE_LIMIT_EXCEEDED = "SIZE_LIMIT_EXCEEDED"
    TIMEOUT = "TIMEOUT"
    UNSUPPORTED_CONTENT_TYPE = "UNSUPPORTED_CONTENT_TYPE"
    PARSE_ERROR = "PARSE_ERROR"
    SKIPPED = "SKIPPED"


# ── Acquired Document Record ──────────────────────────────────────────────────

@dataclass(frozen=True)
class AcquiredDocument:
    """
    Represents an acquired and parsed original government document.
    """
    url: str
    source_id: str
    scheme: str
    title: str
    domain: str
    file_type: str  # 'pdf' or 'html'
    status: AcquisitionStatus
    content_sha256: Optional[str] = None
    page_count: int = 0
    pages: list[Any] = field(default_factory=list)  # list of PageContent
    error_message: Optional[str] = None
    retrieved_at: Optional[str] = None


# ── Summary of External Search for Claim Response ─────────────────────────────

@dataclass
class ExternalSearchSummary:
    """
    Structured summary of external search discovery for a single claim.
    """
    attempted: bool = False
    status: str = "SKIPPED_LOCAL_SUFFICIENT"
    query_used: Optional[str] = None
    candidate_count: int = 0
    validated_count: int = 0
    acquired_count: int = 0
    rejected_count: int = 0
    candidates: list[SourceCandidate] = field(default_factory=list)
    acquired_documents: list[AcquiredDocument] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

