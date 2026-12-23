"""
verity/evaluation/benchmark_schema.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Typed Pydantic v2 schemas for the Verity AI Gold Standard Benchmark Dataset.

Enforces strict validation of:
- Case identifiers, scheme taxonomy, and claim text.
- D8 canonical decision categories.
- Evidence traceability (source IDs, page numbers, verbatim quotes, published/effective dates).
- Annotation lifecycle status, difficulty tiers, and evaluation splits.
"""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from verity.verification.final_decision import DecisionCategory


# ── Canonical Schemes ─────────────────────────────────────────────────────────

CANONICAL_SCHEMES = (
    "PM-KISAN",
    "Ayushman Bharat PM-JAY",
    "PM Awas Yojana Urban",
    "PM Ujjwala Yojana",
    "National Scholarship Portal - CSSS",
)

SCHEME_ALIASES: dict[str, str] = {
    "pm-kisan": "PM-KISAN",
    "pmkisan": "PM-KISAN",
    "pm kisan": "PM-KISAN",
    "pm-jay": "Ayushman Bharat PM-JAY",
    "pmjay": "Ayushman Bharat PM-JAY",
    "ayushman bharat": "Ayushman Bharat PM-JAY",
    "ayushman bharat pm-jay": "Ayushman Bharat PM-JAY",
    "pmay-u": "PM Awas Yojana Urban",
    "pmayu": "PM Awas Yojana Urban",
    "pm awas yojana urban": "PM Awas Yojana Urban",
    "pm awas yojana - urban": "PM Awas Yojana Urban",
    "pmuy": "PM Ujjwala Yojana",
    "pm ujjwala yojana": "PM Ujjwala Yojana",
    "ujjwala": "PM Ujjwala Yojana",
    "csss": "National Scholarship Portal - CSSS",
    "nsp csss": "National Scholarship Portal - CSSS",
    "nsp-csss": "National Scholarship Portal - CSSS",
    "national scholarship portal - csss": "National Scholarship Portal - CSSS",
}


# ── Enumerations ──────────────────────────────────────────────────────────────

class DifficultyLevel(str, Enum):
    """Complexity of factual verification for a benchmark record."""

    EASY = "EASY"          # Direct verbatim passage alignment, explicit numbers
    MEDIUM = "MEDIUM"      # Fact normalization, arithmetic, conditional qualification
    HARD = "HARD"          # Cross-document contradiction, version supersession, temporal cutoff


class AnnotationStatus(str, Enum):
    """Lifecycle review status of a benchmark record."""

    REVIEWED = "REVIEWED"                    # Verified by human expert annotator
    PENDING_REVIEW = "PENDING_REVIEW"        # Evidence-backed proposal awaiting human review
    FLAGGED_AMBIGUOUS = "FLAGGED_AMBIGUOUS"  # Under dispute or policy wording ambiguous
    UNASSIGNED = "UNASSIGNED"                # Candidate claim extracted, label not yet assigned


class SplitType(str, Enum):
    """Target evaluation partition for the benchmark record."""

    DEV = "DEV"                    # Development and tuning partition
    TEST = "TEST"                  # Held-out test evaluation partition
    UNASSIGNED = "UNASSIGNED"      # Not yet assigned to a formal split


class EvidenceRelationship(str, Enum):
    """Relationship of the gold evidence passage to the claim."""

    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    PARTIALLY_SUPPORTS = "partially_supports"
    NEUTRAL = "neutral"


# ── Evidence Models ───────────────────────────────────────────────────────────

class GoldEvidencePassage(BaseModel):
    """
    Structured official evidence passage supporting or refuting a benchmark claim.
    """

    passage_id: str = Field(
        ...,
        description="Chunk identifier or unique evidence passage anchor.",
    )
    source_id: str = Field(
        ...,
        description="Official document source ID matching sources.csv (e.g. 'PMK_2020_GUIDELINES').",
    )
    doc_title: str = Field(
        ...,
        description="Title of the source government document.",
    )
    page_number: Optional[int] = Field(
        default=None,
        ge=1,
        description="1-based page number within the source document, if available.",
    )
    passage_quote: str = Field(
        ...,
        min_length=10,
        description="Verbatim excerpt from the official document.",
    )
    published_date: Optional[str] = Field(
        default=None,
        description="ISO publication date of the document (YYYY-MM-DD).",
    )
    effective_date: Optional[str] = Field(
        default=None,
        description="ISO effective date of the scheme provision (YYYY-MM-DD).",
    )
    relationship: EvidenceRelationship = Field(
        default=EvidenceRelationship.SUPPORTS,
        description="Semantic relationship of this passage to the claim.",
    )

    @field_validator("passage_quote")
    @classmethod
    def validate_quote(cls, v: str) -> str:
        trimmed = v.strip()
        if len(trimmed) < 10:
            raise ValueError("passage_quote must be at least 10 non-whitespace characters.")
        return trimmed

    @field_validator("published_date", "effective_date")
    @classmethod
    def validate_date_format(cls, v: Optional[str]) -> Optional[str]:
        if not v:
            return None
        trimmed = str(v).strip()
        # Accept YYYY-MM-DD or YYYY-MM or YYYY
        try:
            if len(trimmed) == 10:
                date.fromisoformat(trimmed)
            elif len(trimmed) == 7:
                date.fromisoformat(f"{trimmed}-01")
            elif len(trimmed) == 4 and trimmed.isdigit():
                date.fromisoformat(f"{trimmed}-01-01")
        except ValueError as exc:
            raise ValueError(f"Invalid date format: {v!r}. Expected ISO format YYYY-MM-DD.") from exc
        return trimmed


# ── Benchmark Record Model ────────────────────────────────────────────────────

class BenchmarkRecord(BaseModel):
    """
    Gold standard benchmark record for evaluating Verity AI.
    """

    case_id: str = Field(
        ...,
        description="Unique identifier for the benchmark case (e.g. 'BENCH-PMK-001').",
    )
    scheme: str = Field(
        ...,
        description="Canonical name of the Indian government scheme evaluated.",
    )
    retrieval_scheme: Optional[str] = Field(
        default=None,
        description=(
            "Optional runtime retrieval target scheme override "
            "for controlled robustness evaluation."
        ),
    )
    claim_text: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="The atomic factual claim to be verified.",
    )
    reference_date: Optional[str] = Field(
        default=None,
        description="Reference evaluation date in ISO format (YYYY-MM-DD).",
    )
    expected_category: Optional[DecisionCategory] = Field(
        default=None,
        description="Expected canonical D8 verification decision category.",
    )
    gold_evidence: list[GoldEvidencePassage] = Field(
        default_factory=list,
        description="List of official ground-truth evidence passages.",
    )
    gold_source_ids: list[str] = Field(
        default_factory=list,
        description="Convenience list of source IDs referenced by gold evidence.",
    )
    gold_page_numbers: list[int] = Field(
        default_factory=list,
        description="Convenience list of page numbers referenced by gold evidence.",
    )
    gold_passage_quotes: list[str] = Field(
        default_factory=list,
        description="Convenience list of exact passage quotes.",
    )
    annotation_rationale: str = Field(
        default="",
        description="Detailed justification for the assigned expected category.",
    )
    annotation_status: AnnotationStatus = Field(
        default=AnnotationStatus.PENDING_REVIEW,
        description="Current verification and review status of this record.",
    )
    difficulty: DifficultyLevel = Field(
        default=DifficultyLevel.MEDIUM,
        description="Assessment difficulty level for this record.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Semantic taxonomy tags (e.g. ['benefit_amount', 'eligibility']).",
    )
    split: SplitType = Field(
        default=SplitType.UNASSIGNED,
        description="Evaluation partition assignment (DEV, TEST, or UNASSIGNED).",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Optional internal annotator notes or edge case explanations.",
    )

    @field_validator("case_id")
    @classmethod
    def validate_case_id(cls, v: str) -> str:
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("case_id cannot be empty.")
        return trimmed

    @field_validator("scheme")
    @classmethod
    def normalize_scheme(cls, v: str) -> str:
        trimmed = v.strip()
        lower_v = trimmed.lower()
        if lower_v in SCHEME_ALIASES:
            return SCHEME_ALIASES[lower_v]
        if trimmed in CANONICAL_SCHEMES:
            return trimmed
        raise ValueError(
            f"Invalid scheme: {v!r}. Must be one of: {list(CANONICAL_SCHEMES)}"
        )

    @field_validator("retrieval_scheme")
    @classmethod
    def validate_retrieval_scheme(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            trimmed = v.strip()
            if not trimmed:
                raise ValueError("retrieval_scheme cannot be empty or whitespace-only if provided.")
            return trimmed
        return None

    @field_validator("claim_text")
    @classmethod
    def validate_claim_text(cls, v: str) -> str:
        trimmed = v.strip()
        if len(trimmed) < 5:
            raise ValueError("claim_text must contain at least 5 characters.")
        return trimmed

    @field_validator("reference_date")
    @classmethod
    def validate_ref_date(cls, v: Optional[str]) -> Optional[str]:
        if not v:
            return None
        trimmed = str(v).strip()
        try:
            date.fromisoformat(trimmed[:10])
        except ValueError as exc:
            raise ValueError(f"reference_date must be valid ISO YYYY-MM-DD: {v!r}") from exc
        return trimmed[:10]

    @model_validator(mode="after")
    def sync_convenience_lists(self) -> BenchmarkRecord:
        """Synchronize convenience projection lists from gold_evidence if empty."""
        if self.gold_evidence:
            if not self.gold_source_ids:
                sids: list[str] = []
                for ge in self.gold_evidence:
                    if ge.source_id and ge.source_id not in sids:
                        sids.append(ge.source_id)
                object.__setattr__(self, "gold_source_ids", sids)

            if not self.gold_page_numbers:
                pages: list[int] = []
                for ge in self.gold_evidence:
                    if ge.page_number is not None and ge.page_number not in pages:
                        pages.append(ge.page_number)
                object.__setattr__(self, "gold_page_numbers", pages)

            if not self.gold_passage_quotes:
                quotes = [ge.passage_quote for ge in self.gold_evidence if ge.passage_quote]
                object.__setattr__(self, "gold_passage_quotes", quotes)

        return self

