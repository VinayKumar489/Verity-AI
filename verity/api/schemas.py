"""
verity/api/schemas.py
~~~~~~~~~~~~~~~~~~~~~
Exposes request and response schemas for the Verity AI HTTP API layer.
Imports canonical contracts from the verification service layer.
"""
from __future__ import annotations

from verity.services.schemas import (
    ClaimVerificationResult,
    ClassificationSummary,
    ConflictItemSummary,
    ConsistencySummary,
    ContradictionSummary,
    DiscoveredCandidateSummary,
    ExternalSearchSummaryModel,
    FactComparisonSummary,
    NLISummary,
    ProvenanceRecordSummary,
    ProvenanceSummary,
    RankedEvidenceSummary,
    SourceReliabilitySummary,
    SynthesisSummary,
    TemporalSummary,
    VerifyRequest,
    VerifyResponse,
)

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
]
