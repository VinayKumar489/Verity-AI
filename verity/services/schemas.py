"""
verity/services/schemas.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
Pydantic v2 request and response schemas for Verity AI verification service.
Enforces validation rules, provenance data structures, and synthesis summaries.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


# ── Request Schemas ───────────────────────────────────────────────────────────

class VerifyRequest(BaseModel):
    """
    Request payload for claim-by-claim verification of an LLM-generated answer.
    """

    answer: str = Field(
        ...,
        min_length=5,
        max_length=20000,
        description="The raw LLM-generated answer text to be verified.",
        examples=["The PM-KISAN scheme provides ₹6,000 annually in three installments to eligible farmers."],
    )
    scheme: Optional[str] = Field(
        default=None,
        max_length=200,
        description="Optional name of the government scheme to contextualize evidence retrieval (e.g. 'PM-KISAN').",
        examples=["PM-KISAN"],
    )
    reference_date: Optional[str] = Field(
        default=None,
        description="Optional reference date (YYYY-MM-DD) for temporal and policy version validation.",
        examples=["2024-01-01"],
    )
    source_answer_id: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Optional caller-provided unique identifier for the answer.",
        examples=["ans-pmk-sample-01"],
    )
    enable_external_search: Optional[bool] = Field(
        default=None,
        description="Whether to permit external Tavily search discovery if local evidence is insufficient or absent.",
    )
    external_search_consent: Optional[bool] = Field(
        default=False,
        description="Explicit user consent required before querying external Tavily web search.",
    )
    retrieval_mode: Optional[str] = Field(
        default="LOCAL_C4",
        description="Operating retrieval mode: 'LOCAL_C4' (default) or 'EXTERNAL_OFFICIAL'.",
    )
    custom_scheme_name: Optional[str] = Field(
        default=None,
        max_length=150,
        description="Custom government scheme name when scheme='OTHER' and retrieval_mode='EXTERNAL_OFFICIAL'.",
    )
    government_level: Optional[str] = Field(
        default=None,
        description="Government level for custom schemes: 'CENTRAL' or 'STATE'.",
    )
    state: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Official Indian State/UT name when government_level='STATE'.",
    )
    persist: Optional[bool] = Field(
        default=None,
        description="Whether to persist the verification run and associated records in the PostgreSQL database.",
    )
    client_request_id: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Optional client-generated request ID used to poll live stage progress.",
    )

    @field_validator("answer")
    @classmethod
    def validate_answer_not_blank(cls, v: str) -> str:
        trimmed = v.strip()
        if len(trimmed) < 5:
            raise ValueError("Answer must contain at least 5 non-whitespace characters.")
        return trimmed

    @field_validator("reference_date")
    @classmethod
    def validate_reference_date_format(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        trimmed = v.strip()
        if not trimmed:
            return None
        try:
            date.fromisoformat(trimmed)
        except ValueError as exc:
            raise ValueError(f"reference_date must be in valid ISO format YYYY-MM-DD, got: {v!r}") from exc
        return trimmed


# ── Nested Response Schemas ───────────────────────────────────────────────────

class ClassificationSummary(BaseModel):
    primary_category: str
    secondary_categories: list[str] = Field(default_factory=list)
    confidence: float
    rationale: str = ""


class RankedEvidenceSummary(BaseModel):
    evidence_id: str
    chunk_id: str
    rank: int
    ranking_score: float
    relationship: str
    similarity_score: float
    confidence: float
    doc_title: Optional[str] = None
    source_url: Optional[str] = None
    published_date: Optional[str] = None
    effective_date: Optional[str] = None
    version_label: Optional[str] = None
    authority_tier: Optional[int] = None
    start_page: Optional[int] = None
    end_page: Optional[int] = None
    evidence_text: str = ""
    is_external: bool = False
    content_sha256: Optional[str] = None
    ranking_reasons: list[str] = Field(default_factory=list)


class NLISummary(BaseModel):
    evidence_id: str
    predicted_label: str
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    model_name: str


class FactComparisonSummary(BaseModel):
    comparison_id: str
    comparison_type: str
    status: str
    explanation: str


class ConsistencySummary(BaseModel):
    evidence_id: str
    overall_status: str
    matched_count: int
    mismatched_count: int
    comparisons: list[FactComparisonSummary] = Field(default_factory=list)


class TemporalSummary(BaseModel):
    evidence_id: str
    temporal_status: str
    explanation: str
    reference_date: Optional[str] = None
    effective_date: Optional[str] = None
    published_date: Optional[str] = None
    version_label: Optional[str] = None


class ConflictItemSummary(BaseModel):
    conflict_id: str
    evidence_id_a: str
    evidence_id_b: str
    conflict_type: str
    severity: str
    explanation: str


class ContradictionSummary(BaseModel):
    analysis_status: str
    conflict_count: int
    unresolved_count: int
    conflicts: list[ConflictItemSummary] = Field(default_factory=list)


class SourceReliabilitySummary(BaseModel):
    source_id: str
    authority_tier: int
    reliability_label: str
    composite_score: float
    document_type: str
    domain: Optional[str] = None


class ProvenanceSummary(BaseModel):
    evidence_id: Optional[str] = None
    source_id: Optional[str] = None
    source_identity_status: str
    traceability_status: str
    document_integrity_status: str
    freshness_status: str


class SynthesisSummary(BaseModel):
    total_evidence_count: int
    supporting_count: int
    contradicting_count: int
    other_count: int
    disagreements_count: int
    disagreements: list[dict[str, Any]] = Field(default_factory=list)
    missing_signals: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class ProvenanceRecordSummary(BaseModel):
    claim_id: str
    evidence_id: str
    source: str
    document: str
    passage_id: str
    page: Optional[int] = None
    exact_quote: str


class DiscoveredCandidateSummary(BaseModel):
    url: str
    domain: str
    title: str
    status: str
    authority_tier: Optional[int] = None
    rejection_reason: Optional[str] = None
    is_valid: bool = False


class ExternalSearchSummaryModel(BaseModel):
    attempted: bool = False
    status: str = "SKIPPED_LOCAL_SUFFICIENT"
    query_used: Optional[str] = None
    candidate_count: int = 0
    validated_count: int = 0
    acquired_count: int = 0
    rejected_count: int = 0
    failure_category: Optional[str] = None
    candidates: list[DiscoveredCandidateSummary] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ClaimDecisionSummary(BaseModel):
    category: str
    decision_strength: float
    reasons: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradicting_evidence_ids: list[str] = Field(default_factory=list)
    key_quotes: list[str] = Field(default_factory=list)
    temporal_considerations: list[str] = Field(default_factory=list)
    source_reliability_notes: list[str] = Field(default_factory=list)
    unresolved_conflicts: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    explanation: str = ""


class OverallDecisionSummary(BaseModel):
    category: str
    decision_strength: float
    claims_breakdown: dict[str, int] = Field(default_factory=dict)
    total_claims: int = 0
    summary: str = ""
    unresolved_conflicts_count: int = 0
    limitations: list[str] = Field(default_factory=list)


class ClaimVerificationResult(BaseModel):
    claim_id: str
    claim_text: str
    claim_index: int
    status: str
    classification: Optional[ClassificationSummary] = None
    evidence_count: int = 0
    ranked_evidence: list[RankedEvidenceSummary] = Field(default_factory=list)
    nli_results: list[NLISummary] = Field(default_factory=list)
    consistency_results: list[ConsistencySummary] = Field(default_factory=list)
    temporal_results: list[TemporalSummary] = Field(default_factory=list)
    contradiction_analysis: Optional[ContradictionSummary] = None
    source_reliability: list[SourceReliabilitySummary] = Field(default_factory=list)
    provenance_validation: list[ProvenanceSummary] = Field(default_factory=list)
    synthesis: Optional[SynthesisSummary] = None
    final_decision: Optional[ClaimDecisionSummary] = None
    provenance_trail: list[ProvenanceRecordSummary] = Field(default_factory=list)
    external_search: Optional[ExternalSearchSummaryModel] = None
    error_message: Optional[str] = None


class VerifyResponse(BaseModel):
    """
    Structured response containing claim-by-claim verification and provenance analysis.
    """

    request_id: str
    answer_id: str
    query_scheme: Optional[str] = None
    reference_date: Optional[str] = None
    claim_count: int
    claims: list[ClaimVerificationResult] = Field(default_factory=list)
    summary: str
    status: str
    processing_time_ms: float
    external_search_attempted: bool = False
    retrieval_mode: str = Field(default="LOCAL_C4")
    runtime_profile: Optional[str] = Field(default=None)
    custom_scheme_name: Optional[str] = Field(default=None)
    government_level: Optional[str] = Field(default=None)
    state: Optional[str] = Field(default=None)
    external_search_metadata: Optional[dict[str, Any]] = Field(default=None)
    limitations: list[str] = Field(default_factory=list)
    created_at: str
    overall_decision: Optional[OverallDecisionSummary] = None
    verification_id: Optional[str] = Field(
        default=None,
        description="Primary key UUID string of the persisted VerificationRun record, if saved.",
    )
    persistence_status: str = Field(
        default="NOT_REQUESTED",
        description="Persistence status indicator ('NOT_REQUESTED', 'PERSISTED', 'FAILED', 'DISABLED').",
    )
    persistence_error: Optional[str] = Field(
        default=None,
        description="Sanitized diagnostic error message if database persistence failed.",
    )

