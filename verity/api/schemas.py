"""
verity/api/schemas.py
~~~~~~~~~~~~~~~~~~~~~
Exposes request and response schemas for the Verity AI HTTP API layer.
Imports canonical contracts from the verification service layer and defines
read-only schemas for the verification history endpoints.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from verity.services.schemas import (
    ClaimDecisionSummary,
    ClaimVerificationResult,
    ClassificationSummary,
    ConflictItemSummary,
    ConsistencySummary,
    ContradictionSummary,
    DiscoveredCandidateSummary,
    ExternalSearchSummaryModel,
    FactComparisonSummary,
    NLISummary,
    OverallDecisionSummary,
    ProvenanceRecordSummary,
    ProvenanceSummary,
    RankedEvidenceSummary,
    SourceReliabilitySummary,
    SynthesisSummary,
    TemporalSummary,
    VerifyRequest,
    VerifyResponse,
)


# ── History Response Schemas ───────────────────────────────────────────────────

class VerificationRunSummaryResponse(BaseModel):
    """
    Summary view of a verification execution session for list responses.
    """
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    request_id: Optional[str] = None
    source_answer_id: Optional[str] = None
    query_scheme: Optional[str] = None
    reference_date: Optional[date] = None
    status: str
    claims_count: int
    processing_time_ms: Optional[float] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class VerificationRunDetailResponse(VerificationRunSummaryResponse):
    """
    Full detail view of a single verification run including input answer,
    narrative synthesis summary, error details, and start time.
    """
    input_answer: str
    summary: Optional[str] = None
    processing_error: Optional[str] = None
    started_at: datetime


class VerificationListResponse(BaseModel):
    """
    Paginated list of verification runs with metadata.
    """
    items: list[VerificationRunSummaryResponse]
    total: int
    limit: int
    offset: int
    has_more: bool


class ClaimHistoryResponse(BaseModel):
    """
    Extracted factual claim record retrieved from verification history.
    """
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    verification_id: uuid.UUID
    claim_identifier: str
    claim_text: str
    claim_index: int
    claim_type: str
    status: str
    classification_category: Optional[str] = None
    classification_confidence: Optional[float] = None
    classification_rationale: Optional[str] = None
    created_at: datetime


class EvidenceHistoryResponse(BaseModel):
    """
    Evidence record retrieved from verification history.
    """
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    claim_id: uuid.UUID
    evidence_identifier: Optional[str] = None
    chunk_id: Optional[str] = None
    source_id: str
    source_title: Optional[str] = None
    source_url: Optional[str] = None
    scheme_name: Optional[str] = None
    rank: int
    page_number: Optional[int] = None
    end_page: Optional[int] = None
    similarity_score: Optional[float] = None
    composite_score: Optional[float] = None
    confidence: Optional[float] = None
    relationship_type: Optional[str] = None
    is_external: bool = False
    content_sha256: Optional[str] = None
    passage_quote: str
    created_at: datetime


class SignalHistoryResponse(BaseModel):
    """
    Verification assessment signal (D1–D7) retrieved from history.
    Preserves granular diagnostic features and JSON payloads.
    """
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    claim_id: uuid.UUID
    signal_name: str
    signal_status: str
    confidence: Optional[float] = None
    details: Optional[dict[str, Any]] = None
    explanation: Optional[str] = None
    created_at: datetime


__all__ = [
    "VerifyRequest",
    "VerifyResponse",
    "ClaimVerificationResult",
    "ClassificationSummary",
    "RankedEvidenceSummary",
    "NLISummary",
    "FactComparisonSummary",
    "ConsistencySummary",
    "TemporalSummary",
    "ConflictItemSummary",
    "ContradictionSummary",
    "SourceReliabilitySummary",
    "ProvenanceSummary",
    "SynthesisSummary",
    "ProvenanceRecordSummary",
    "DiscoveredCandidateSummary",
    "ExternalSearchSummaryModel",
    "VerificationRunSummaryResponse",
    "VerificationRunDetailResponse",
    "VerificationListResponse",
    "ClaimHistoryResponse",
    "EvidenceHistoryResponse",
    "SignalHistoryResponse",
]
