"""
verity/claims/matcher.py
~~~~~~~~~~~~~~~~~~~~~~~~
C4 – Claim-Evidence Matching Module.

Compares an extracted factual claim against each retrieved evidence passage
to determine the semantic relationship between them.

Relationship Labels
-------------------
- SUPPORTS              : Evidence directly confirms the central assertion and qualifiers.
- CONTRADICTS           : Evidence directly conflicts with numbers, dates, negations, or criteria.
- PARTIALLY_SUPPORTS    : Evidence confirms some components but omits others.
- NOT_RELEVANT          : Evidence does not address the claim subject matter.
- INSUFFICIENT_EVIDENCE : Evidence is too incomplete or ambiguous to determine a relationship.

Important Verification Boundaries
---------------------------------
C4 is purely a semantic matching and cross-referencing stage. It does NOT:
- Issue final TRUE/FALSE verdicts.
- Calculate final trust scores.
- Determine source reliability or temporal validity.

Design & Immutability Note
--------------------------
``ClaimEvidenceMatch`` is shallowly immutable (via ``dataclass(frozen=True)``).
Nested collections (``metadata``, ``matched_details``, etc.) are standard Python
data structures. The ``confidence`` attribute is a model-reported score in [0.0, 1.0],
not a statistically calibrated posterior probability.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from verity.claims.classifier import (
    ClaimClassification,
    InvalidConfidenceError as BaseConfidenceError,
)
from verity.claims.extractor import ExtractedClaim
from verity.schemas import Claim

if TYPE_CHECKING:
    from verity.llm.gemini_client import GeminiClient
    from verity.retrieval.retriever import EvidenceResult

logger = logging.getLogger(__name__)


# ── Relationship Labels ───────────────────────────────────────────────────────

class MatchRelationship(str, Enum):
    """
    Semantic relationship between an atomic factual claim and an evidence passage.
    """

    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    PARTIALLY_SUPPORTS = "PARTIALLY_SUPPORTS"
    NOT_RELEVANT = "NOT_RELEVANT"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class MatcherError(Exception):
    """Base exception for claim-evidence matching failures."""


class MatcherAPIError(MatcherError):
    """Raised when the underlying LLM call fails or times out."""


class MatcherParsingError(MatcherError):
    """Raised when the LLM output cannot be parsed into valid matches."""


class MatcherIncompleteError(MatcherError):
    """Raised when the LLM response has incomplete evidence index coverage after retry."""

    def __init__(
        self,
        message: str,
        missing_indices: list[int] | None = None,
        received_indices: list[int] | None = None,
    ) -> None:
        super().__init__(message)
        self.missing_indices = missing_indices or []
        self.received_indices = received_indices or []


class InvalidRelationshipError(MatcherError):
    """Raised when an unrecognized relationship label is encountered."""


class InvalidConfidenceError(MatcherError, BaseConfidenceError):
    """Raised when confidence score is not a finite float in [0.0, 1.0]."""


# ── Matching Result Structure ─────────────────────────────────────────────────

@dataclass(frozen=True)
class ClaimEvidenceMatch:
    """
    Shallow-immutable representation of a claim-evidence matching assessment.

    Note: Nested collections (metadata, matched_details, etc.) are standard
    structures. The confidence score is model-reported, not a calibrated probability.

    Attributes
    ----------
    match_id            : Deterministic match ID (e.g. 'match-claim-ev').
    claim_id            : ID of the evaluated claim.
    evidence_id         : ID of the evaluated evidence passage.
    chunk_id            : Underlying document chunk ID.
    claim_text          : Original text of the factual claim.
    evidence_text       : Text of the evidence passage.
    relationship        : Semantic relationship (:class:`MatchRelationship`).
    confidence          : Model-reported confidence score in [0.0, 1.0].
    rationale           : Concise explanation for the assigned relationship.
    matched_details     : Specific facts/elements confirmed by evidence.
    conflicting_details : Specific facts/elements contradicted by evidence.
    missing_details     : Elements of the claim not addressed by evidence.
    source_id           : Document identifier from sources.csv (or None).
    scheme              : Government scheme name (or None).
    doc_title           : Human-readable document title (or None).
    source_url          : Canonical source URL (or None).
    published_date      : Publication date as ISO string (or None).
    effective_date      : Policy effective date as ISO string (or None).
    version_label       : Document version label (or None).
    authority_tier      : Authority tier (1-3) or None.
    start_page          : Starting page in source document (or None).
    end_page            : Ending page in source document (or None).
    source_file         : Path to the raw document file (or None).
    metadata            : Merged provenance metadata dictionary.
    """

    match_id: str
    claim_id: str
    evidence_id: str
    chunk_id: str
    claim_text: str
    evidence_text: str
    relationship: MatchRelationship
    confidence: float
    rationale: str
    matched_details: list[str] = field(default_factory=list)
    conflicting_details: list[str] = field(default_factory=list)
    missing_details: list[str] = field(default_factory=list)
    source_id: str | None = None
    scheme: str | None = None
    doc_title: str | None = None
    source_url: str | None = None
    published_date: str | None = None
    effective_date: str | None = None
    version_label: str | None = None
    authority_tier: int | None = None
    start_page: int | None = None
    end_page: int | None = None
    source_file: str | None = None
    similarity_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_match_assessment(
        cls,
        claim_id: str,
        claim_text: str,
        evidence: EvidenceResult,
        relationship: MatchRelationship,
        confidence: float,
        rationale: str,
        matched_details: list[str] | None = None,
        conflicting_details: list[str] | None = None,
        missing_details: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "ClaimEvidenceMatch":
        """Construct ClaimEvidenceMatch preserving all provenance from EvidenceResult."""
        match_id = f"match-{claim_id}-{evidence.evidence_id}"
        merged_meta = dict(evidence.metadata or {})
        if metadata:
            merged_meta.update(metadata)

        return cls(
            match_id=match_id,
            claim_id=claim_id,
            evidence_id=evidence.evidence_id,
            chunk_id=evidence.chunk_id,
            claim_text=claim_text,
            evidence_text=evidence.evidence_text,
            relationship=relationship,
            confidence=confidence,
            rationale=rationale,
            matched_details=matched_details or [],
            conflicting_details=conflicting_details or [],
            missing_details=missing_details or [],
            source_id=evidence.source_id,
            scheme=evidence.scheme,
            doc_title=evidence.doc_title,
            source_url=evidence.source_url,
            published_date=evidence.published_date,
            effective_date=evidence.effective_date,
            version_label=evidence.version_label,
            authority_tier=evidence.authority_tier,
            start_page=evidence.start_page,
            end_page=evidence.end_page,
            source_file=evidence.source_file,
            similarity_score=evidence.similarity_score,
            metadata=merged_meta,
        )


# ── System Prompt & JSON Schema ───────────────────────────────────────────────

_MATCHER_SYSTEM_INSTRUCTION = """\
You are an expert semantic claim-evidence matching engine for Verity AI, verifying Indian government scheme assertions.

Your task:
Compare an extracted factual claim against each supplied evidence passage and assess the precise factual relationship between them.

Relationships:
1. SUPPORTS:
   The evidence directly confirms the central assertion and all its important qualifiers (numbers, dates, criteria).
2. CONTRADICTS:
   The evidence directly conflicts with the assertion (e.g. wrong amount, conflicting date, opposite negation, or incompatible exclusion).
3. PARTIALLY_SUPPORTS:
   The evidence confirms some parts of the claim, but fails to confirm other material qualifiers or conditions.
4. NOT_RELEVANT:
   The evidence does not address the claim's subject matter.
5. INSUFFICIENT_EVIDENCE:
   The passage mentions the scheme or topic, but is too vague, partial, or ambiguous to determine a meaningful support or contradiction.

MANDATORY INDEX COVERAGE RULES:
- You are provided with N evidence passages labeled [Evidence 0] through [Evidence N-1].
- You MUST evaluate EVERY single evidence passage and return EXACTLY ONE match object for each evidence index from 0 to N-1 in the 'matches' list.
- Every index from 0 through N-1 must be present in 'matches'.
- NEVER omit an evidence passage. If an evidence passage does not mention or relate to the claim, you MUST explicitly assign it relationship "NOT_RELEVANT".
- If an evidence passage cannot be conclusively assessed, you MUST explicitly assign it relationship "INSUFFICIENT_EVIDENCE". Do NOT omit it.
- NO duplicate evidence indices are permitted.
- NO out-of-range evidence indices (less than 0 or greater than or equal to N) are permitted.

Other crucial rules:
- Do NOT treat missing evidence as a contradiction. If the evidence simply does not mention something, label it NOT_RELEVANT or INSUFFICIENT_EVIDENCE.
- Preserve and strictly evaluate numbers, dates, currency, negations, eligibility conditions, and exclusion criteria.
- Boundary Operators and Quantile Cohorts:
  * Recognize complementary quantile cohort formulations: "Top Xth percentile" or "Top X% of candidates" defines an upper quantile cohort corresponding to an administrative cutoff of (100 - X)th percentile (e.g. "Top 20th percentile list" corresponds to "above 80th percentile of successful candidates"). Do NOT classify equivalent complementary cohorts as CONTRADICTS.
  * Distinguish strict inequalities ("above C", "greater than C") from inclusive inequalities ("at least C", "C or above", "C or more", ">= C"). While informal policy text may describe the same cohort, strict mathematical verification distinguishes strict (>) from inclusive (>=) boundaries when boundary candidates are tested.
  * Contrastingly, percentage marks (e.g. "50% marks" or "80% marks in Class XII") represent absolute exam scores, which are NOT equivalent to percentile ranks (relative standing in a cohort). Do NOT equate percentage marks with percentile ranks.
- Genuine Contradictions:
  * Incompatible numbers (e.g. "above 80th percentile" vs "above 50th percentile", or "Top 20%" vs "Bottom 20%"), wrong scheme names, incompatible exclusion criteria, opposite negations, or differing benefit amounts MUST be classified as CONTRADICTS.
- Do NOT decide whether the claim is ultimately true or false in reality; evaluate ONLY the relationship to the provided text.
- Do NOT rewrite the claim or the evidence. Do NOT add outside knowledge.
- Confidence must be a float between 0.0 and 1.0.

Output MUST be strict JSON:
{
  "matches": [
    {
      "evidence_index": 0,
      "relationship": "SUPPORTS",
      "confidence": 0.95,
      "rationale": "Evidence confirms the exact annual payment amount and beneficiary group.",
      "matched_details": ["₹6,000 per year", "landholding farmers"],
      "conflicting_details": [],
      "missing_details": []
    }
  ]
}
"""

_MATCHER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "evidence_index": {
                        "type": "integer",
                        "description": "0-based integer index of the evaluated evidence passage.",
                    },
                    "relationship": {
                        "type": "string",
                        "enum": [
                            "SUPPORTS",
                            "CONTRADICTS",
                            "PARTIALLY_SUPPORTS",
                            "NOT_RELEVANT",
                            "INSUFFICIENT_EVIDENCE",
                        ],
                        "description": "Factual semantic relationship to the claim.",
                    },
                    "confidence": {
                        "type": "number",
                        "description": "Confidence score between 0.0 and 1.0.",
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Concise factual explanation for the assigned relationship.",
                    },
                    "matched_details": {"type": "array", "items": {"type": "string"}},
                    "conflicting_details": {"type": "array", "items": {"type": "string"}},
                    "missing_details": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["evidence_index", "relationship", "confidence", "rationale"],
            },
        }
    },
    "required": ["matches"],
}

_COMPACT_MATCHER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "evidence_index": {
                        "type": "integer",
                        "description": "0-based integer index of the evaluated evidence passage.",
                    },
                    "relationship": {
                        "type": "string",
                        "enum": [
                            "SUPPORTS",
                            "CONTRADICTS",
                            "PARTIALLY_SUPPORTS",
                            "NOT_RELEVANT",
                            "INSUFFICIENT_EVIDENCE",
                        ],
                        "description": "Factual semantic relationship to the claim.",
                    },
                    "confidence": {
                        "type": "number",
                        "description": "Confidence score between 0.0 and 1.0.",
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Concise factual explanation for the assigned relationship (1-2 sentences).",
                    },
                },
                "required": ["evidence_index", "relationship", "confidence", "rationale"],
            },
        }
    },
    "required": ["matches"],
}

_ULTRA_REL_MAP: dict[str, str] = {
    "S": "SUPPORTS",
    "C": "CONTRADICTS",
    "P": "PARTIALLY_SUPPORTS",
    "N": "NOT_RELEVANT",
    "I": "INSUFFICIENT_EVIDENCE",
}

_ULTRA_COMPACT_SYSTEM_INSTRUCTION = (
    "Evaluate each evidence passage against the claim. "
    "Return ONLY compact JSON {\"m\":[{\"i\":0,\"r\":\"S|C|P|N|I\",\"c\":0.9}]} "
    "where i=0-based index, r=S(SUPPORTS)/C(CONTRADICTS)/P(PARTIALLY_SUPPORTS)/N(NOT_RELEVANT)/I(INSUFFICIENT_EVIDENCE), c=confidence 0..1. "
    "No prose or rationale."
)

_ULTRA_COMPACT_MATCHER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "m": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "i": {"type": "integer"},
                    "r": {"type": "string", "enum": ["S", "C", "P", "N", "I"]},
                    "c": {"type": "number"},
                },
                "required": ["i", "r", "c"],
            },
        }
    },
    "required": ["m"],
}

_ULTRA_COMPACT_REPAIR_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "m": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "i": {"type": "integer"},
                    "r": {"type": "string", "enum": ["S", "C", "P", "N", "I"]},
                    "c": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
                "required": ["i", "r", "c"],
            },
        }
    },
    "required": ["m"],
}


# ── Compact Schema Normalization & Adapter Layer ─────────────────────────────

class CompactSchemaAdapter:
    """
    Dedicated normalization and adapter layer for compact C4 model responses.

    Normalizes compact model output into standard internal ClaimEvidenceMatch instances
    while preserving deterministic comparator authority over percentiles, numbers,
    boundaries, populations, and tails.
    """

    @staticmethod
    def _is_strict_inclusive_boundary_mismatch(comp: Any) -> bool:
        """
        Check if a FactComparison MISMATCH is strictly a difference between
        strict (> or <) and inclusive (>= or <=) operators on the exact same
        cutoff, tail, and reference population (Rule 3).
        """
        if getattr(comp, "comparison_type", "") != "PERCENTILE":
            return False
        c = getattr(comp, "claim_fact", None)
        e = getattr(comp, "evidence_fact", None)
        if c is None or e is None:
            return False

        c_meta = getattr(c, "metadata", {}) or {}
        e_meta = getattr(e, "metadata", {}) or {}

        c_op = str(c_meta.get("normalized_boundary_operator", c_meta.get("boundary_operator", ""))).upper()
        e_op = str(e_meta.get("normalized_boundary_operator", e_meta.get("boundary_operator", ""))).upper()

        is_upper_pair = c_op in ("ABOVE", "AT_LEAST") and e_op in ("ABOVE", "AT_LEAST")
        is_lower_pair = c_op in ("BELOW", "AT_MOST") and e_op in ("BELOW", "AT_MOST")

        if not ((is_upper_pair or is_lower_pair) and c_op != e_op):
            return False

        # Verify cutoff equality
        cv = getattr(c, "normalized_value", None)
        ev = getattr(e, "normalized_value", None)
        if cv is None or ev is None or not math.isclose(float(cv), float(ev), abs_tol=0.1):
            return False

        # Verify population and stream compatibility
        c_stream = c_meta.get("stream")
        e_stream = e_meta.get("stream")
        if c_stream and e_stream and c_stream.lower() != e_stream.lower():
            return False

        c_exam = c_meta.get("examination")
        e_exam = e_meta.get("examination")
        if c_exam and e_exam and c_exam.lower() != e_exam.lower():
            return False

        # Verify tails agree
        c_dir = str(c_meta.get("normalized_direction", "ABOVE")).upper()
        e_dir = str(e_meta.get("normalized_direction", "ABOVE")).upper()
        c_tail = "UPPER" if c_dir in ("UPPER", "ABOVE", "TOP") else ("LOWER" if c_dir in ("LOWER", "BELOW", "BOTTOM") else c_dir)
        e_tail = "UPPER" if e_dir in ("UPPER", "ABOVE", "TOP") else ("LOWER" if e_dir in ("LOWER", "BELOW", "BOTTOM") else e_dir)
        if c_tail != e_tail:
            return False

        return True

    @classmethod
    def adapt(
        cls,
        claim_id: str,
        claim_text: str,
        evidence: EvidenceResult,
        relationship: MatchRelationship,
        confidence: float,
        rationale: str,
        raw_matched: list[str] | None = None,
        raw_conflicting: list[str] | None = None,
        raw_missing: list[str] | None = None,
    ) -> ClaimEvidenceMatch:
        from verity.verification.consistency import ComparisonStatus, check_consistency

        # Execute deterministic fact extraction and verification
        cons_res = check_consistency(claim=claim_text, evidence=evidence.evidence_text)

        matched_details: list[str] = list(raw_matched or [])
        conflicting_details: list[str] = list(raw_conflicting or [])
        missing_details: list[str] = list(raw_missing or [])

        # Categorize comparisons
        genuine_conflicts: list[Any] = []
        strict_inclusive_mismatches: list[Any] = []
        ambiguous_comparisons: list[Any] = []
        matches: list[Any] = []
        missing_comparisons: list[Any] = []

        for comp in cons_res.comparisons:
            if comp.status == ComparisonStatus.MATCH:
                matches.append(comp)
            elif comp.status == ComparisonStatus.MISMATCH:
                if cls._is_strict_inclusive_boundary_mismatch(comp):
                    strict_inclusive_mismatches.append(comp)
                else:
                    genuine_conflicts.append(comp)
            elif comp.status == ComparisonStatus.AMBIGUOUS:
                ambiguous_comparisons.append(comp)
            elif comp.status == ComparisonStatus.CLAIM_VALUE_NOT_FOUND:
                missing_comparisons.append(comp)

        # Populate detail lists from deterministic comparisons if not already present
        if not matched_details and not conflicting_details:
            for comp in matches:
                matched_details.append(f"{comp.comparison_type}: {comp.explanation}")

            for comp in strict_inclusive_mismatches:
                cv = getattr(comp.claim_fact, "normalized_value", None)
                cutoff_str = f" at {cv:g}th percentile" if cv is not None else ""
                matched_details.append(f"{comp.comparison_type} Cutoff: Cutoff threshold{cutoff_str} agrees")
                c_meta = getattr(comp.claim_fact, "metadata", {}) or {}
                e_meta = getattr(comp.evidence_fact, "metadata", {}) or {}
                c_op = c_meta.get("normalized_boundary_operator", c_meta.get("boundary_operator", "strict"))
                e_op = e_meta.get("normalized_boundary_operator", e_meta.get("boundary_operator", "inclusive"))
                missing_details.append(f"{comp.comparison_type} Boundary Qualification: Claim specifies {c_op}, but evidence specifies {e_op}")

            for comp in genuine_conflicts:
                conflicting_details.append(f"{comp.comparison_type} Conflict: {comp.explanation}")

            for comp in ambiguous_comparisons:
                missing_details.append(f"{comp.comparison_type} Ambiguity: {comp.explanation}")

            for comp in missing_comparisons:
                claim_repr = getattr(comp.claim_fact, "original_text", str(comp.claim_fact))
                missing_details.append(f"Unaddressed fact: {claim_repr}")

        final_rel = relationship
        final_conf = confidence
        final_rat = rationale

        # Deterministic Authority Enforcement:
        # Rule 4 & Genuine conflicts: Genuine factual conflicts (opposite tails, conflicting streams/populations,
        # conflicting numbers/dates/polarities) strictly override to CONTRADICTS.
        if genuine_conflicts:
            if final_rel != MatchRelationship.CONTRADICTS:
                final_rel = MatchRelationship.CONTRADICTS
                final_conf = max(final_conf, 0.90)
                mismatch_expl = conflicting_details[0] if conflicting_details else genuine_conflicts[0].explanation
                final_rat = (
                    f"{rationale} [Deterministic Verification: Overridden to CONTRADICTS via authoritative "
                    f"comparator - {mismatch_expl}]"
                )

        # Rule 3: Strict vs inclusive boundary mismatch on identical cutoff (e.g. > 80 vs >= 80)
        # Preserve distinction without treating as outright contradiction.
        # An evidence statement establishing a weaker condition (>= 80) partially supports
        # the claim (> 80), but is insufficient to prove the strict boundary condition.
        elif strict_inclusive_mismatches:
            if final_rel in (MatchRelationship.SUPPORTS, MatchRelationship.CONTRADICTS):
                final_rel = MatchRelationship.PARTIALLY_SUPPORTS
                final_conf = min(final_conf, 0.85) if final_rel == MatchRelationship.SUPPORTS else max(final_conf, 0.80)
                sim_comp = strict_inclusive_mismatches[0]
                c_meta = getattr(sim_comp.claim_fact, "metadata", {}) or {}
                e_meta = getattr(sim_comp.evidence_fact, "metadata", {}) or {}
                c_op = c_meta.get("normalized_boundary_operator", c_meta.get("boundary_operator", "strict"))
                e_op = e_meta.get("normalized_boundary_operator", e_meta.get("boundary_operator", "inclusive"))
                final_rat = (
                    f"{rationale} [Deterministic Verification: Preserved boundary distinction - evidence establishes "
                    f"inclusive boundary ({e_op}) whereas claim requires strict boundary ({c_op}); "
                    f"classified as PARTIALLY_SUPPORTS rather than outright contradiction]"
                )

        # Rule 2: Ambiguous relations (e.g. Top 20% cohort vs at least 80% boundary ties, or approximate)
        # must NOT be converted into SUPPORTS or treated as interchangeable.
        elif ambiguous_comparisons:
            if final_rel == MatchRelationship.SUPPORTS:
                final_rel = MatchRelationship.PARTIALLY_SUPPORTS
                final_conf = min(final_conf, 0.80)
                final_rat = (
                    f"{rationale} [Deterministic Verification: Boundary relation is ambiguous - "
                    f"{ambiguous_comparisons[0].explanation}]"
                )

        # Rule 1: Zero conflicts, valid percentile match (e.g. Top 20% cohort vs above 80th percentile)
        elif matches:
            if final_rel == MatchRelationship.CONTRADICTS:
                percentile_matches = [c for c in matches if c.comparison_type == "PERCENTILE"]
                if percentile_matches:
                    final_rel = MatchRelationship.SUPPORTS
                    final_conf = max(final_conf, 0.90)
                    final_rat = (
                        f"{rationale} [Deterministic Verification: Reconciled as SUPPORTS via authoritative "
                        f"complementary percentile equivalence - {percentile_matches[0].explanation}]"
                    )

        return ClaimEvidenceMatch.from_match_assessment(
            claim_id=claim_id,
            claim_text=claim_text,
            evidence=evidence,
            relationship=final_rel,
            confidence=final_conf,
            rationale=final_rat,
            matched_details=matched_details,
            conflicting_details=conflicting_details,
            missing_details=missing_details,
        )


# ── Matching Engine ───────────────────────────────────────────────────────────

class ClaimEvidenceMatcher:
    """
    Compares factual claims with evidence passages using Gemini structured JSON outputs.

    Parameters
    ----------
    llm_client : Optional pre-configured GeminiClient instance.
    """

    def __init__(
        self,
        llm_client: GeminiClient | None = None,
        compact_schema: bool = False,
        ultra_compact: bool = False,
        reliability_recovery: bool = False,
    ) -> None:
        self._client = llm_client
        self.compact_schema = compact_schema
        self.ultra_compact = ultra_compact
        self.reliability_recovery = reliability_recovery
        self._recovery_audit_log: list[dict[str, Any]] = []

    def _get_client(self) -> Any:
        if self._client is None:
            from verity.llm.factory import get_llm_client
            self._client = get_llm_client()
        return self._client

    @staticmethod
    def _extract_claim_info(claim: ExtractedClaim | ClaimClassification | Claim | str) -> tuple[str, str]:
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

    def match(
        self,
        claim: ExtractedClaim | ClaimClassification | Claim | str,
        evidence: EvidenceResult | Sequence[EvidenceResult],
    ) -> list[ClaimEvidenceMatch]:
        """
        Compare a single claim against one or more EvidenceResult passages.

        Parameters
        ----------
        claim    : The factual claim to match.
        evidence : A single EvidenceResult or a sequence of EvidenceResult objects.

        Returns
        -------
        list[ClaimEvidenceMatch] : Matching assessments preserving evidence order.

        Raises
        ------
        ValueError               : If claim text is empty or evidence has invalid types.
        MatcherAPIError          : If the LLM API call fails.
        MatcherParsingError      : If the LLM response cannot be parsed.
        InvalidRelationshipError : If an unrecognized relationship label is returned.
        InvalidConfidenceError   : If confidence is outside [0.0, 1.0].
        """
        claim_id, claim_text = self._extract_claim_info(claim)
        if not claim_text.strip():
            raise ValueError("Claim text cannot be empty or whitespace-only.")

        from verity.retrieval.retriever import EvidenceResult

        evidence_list: list[EvidenceResult] = (
            [evidence] if isinstance(evidence, EvidenceResult) else list(evidence)
        )

        if not evidence_list:
            logger.debug("Empty evidence list provided for claim '%s'; returning [].", claim_id)
            return []

        for ev in evidence_list:
            if not isinstance(ev, EvidenceResult):
                raise TypeError(f"Expected EvidenceResult instance, got {type(ev).__name__}")

        # Formulate prompt
        formatted_evidence = "\n\n".join(
            f"[Evidence {i}] (Source: {ev.scheme or 'Unknown'}, Page {ev.start_page}):\n{ev.evidence_text}"
            for i, ev in enumerate(evidence_list)
        )

        if self.ultra_compact:
            user_prompt = (
                f"Claim:\n\"{claim_text}\"\n\n"
                f"Passages (0..{len(evidence_list) - 1}):\n{formatted_evidence}\n\n"
                f"Return JSON {{\"m\":[{{\"i\":idx,\"r\":\"S|C|P|N|I\",\"c\":conf}}]}} for all indices 0..{len(evidence_list) - 1}."
            )
            active_schema = _ULTRA_COMPACT_MATCHER_JSON_SCHEMA
            active_sys = _ULTRA_COMPACT_SYSTEM_INSTRUCTION
        else:
            user_prompt = (
                f"Factual Claim:\n\"{claim_text}\"\n\n"
                f"Evidence Passages to evaluate ({len(evidence_list)} passages, indices 0 through {len(evidence_list) - 1}):\n"
                f"{formatted_evidence}\n\n"
                f"MANDATORY: Return a JSON object with 'matches' containing exactly {len(evidence_list)} items, "
                f"one for each index 0 through {len(evidence_list) - 1}. "
                f"Assign 'NOT_RELEVANT' to any passage that does not relate to the claim. Do not omit any index."
            )
            active_schema = _COMPACT_MATCHER_JSON_SCHEMA if self.compact_schema else _MATCHER_JSON_SCHEMA
            active_sys = _MATCHER_SYSTEM_INSTRUCTION

        client = self._get_client()

        # Step 1: Initial call
        try:
            raw_response = client.generate(
                prompt=user_prompt,
                json_mode=True,
                response_schema=active_schema,
                system_instruction=active_sys,
            )
        except Exception as exc:
            logger.error("LLM API call failed during claim-evidence matching: %s", exc)
            raise MatcherAPIError(f"Claim-evidence matching API call failed: {exc}") from exc

        if self.ultra_compact and self.reliability_recovery:
            return self._match_ultra_compact_with_recovery(
                client=client,
                raw_response=raw_response,
                claim_id=claim_id,
                claim_text=claim_text,
                evidence_list=evidence_list,
                formatted_evidence=formatted_evidence,
            )

        parsed_data = self._parse_response(raw_response, expected_count=len(evidence_list))
        raw_matches = parsed_data["matches"]

        # Step 2: Validate indices, duplicates, and coverage
        indexed, missing, duplicates, out_of_range = self._index_and_validate_matches(
            raw_matches=raw_matches,
            expected_count=len(evidence_list),
        )

        # Step 3: If incomplete, make AT MOST ONE targeted repair/retry using original claim and evidence
        if missing or duplicates or out_of_range:
            logger.warning(
                "C4 matcher received incomplete/invalid response for claim '%s': missing=%s, duplicates=%s, out_of_range=%s. "
                "Executing targeted repair retry (attempt 1/1)...",
                claim_id,
                missing,
                duplicates,
                out_of_range,
            )
            repair_prompt = (
                f"Factual Claim:\n\"{claim_text}\"\n\n"
                f"Evidence Passages to evaluate ({len(evidence_list)} passages, indices 0 through {len(evidence_list) - 1}):\n"
                f"{formatted_evidence}\n\n"
                f"CORRECTION REQUIRED:\n"
                f"Your previous response had matching coverage issues:\n"
            )
            if missing:
                repair_prompt += f"- Missing evidence indices: {missing}\n"
            if duplicates:
                repair_prompt += f"- Duplicate evidence indices: {duplicates}\n"
            if out_of_range:
                repair_prompt += f"- Out-of-range evidence indices: {out_of_range}\n"
            repair_prompt += (
                f"\nYou MUST output EXACTLY {len(evidence_list)} match objects in 'matches', "
                f"representing indices 0 through {len(evidence_list) - 1}. "
                f"Every index must appear exactly once. If a passage is irrelevant, assign relationship 'NOT_RELEVANT'. "
                f"Do not omit any index."
            )

            try:
                repaired_response = client.generate(
                    prompt=repair_prompt,
                    json_mode=True,
                    response_schema=active_schema,
                    system_instruction=_MATCHER_SYSTEM_INSTRUCTION,
                )
                repaired_parsed = self._parse_response(repaired_response, expected_count=len(evidence_list))
                repaired_matches = repaired_parsed["matches"]
                repaired_indexed, rep_missing, rep_dup, rep_oor = self._index_and_validate_matches(
                    raw_matches=repaired_matches,
                    expected_count=len(evidence_list),
                )
                if not rep_missing and not rep_dup and not rep_oor:
                    indexed = repaired_indexed
                    missing = rep_missing
                    duplicates = rep_dup
                    out_of_range = rep_oor
                else:
                    # Check if combining valid entries from initial response with repaired entries provides complete coverage
                    combined = dict(indexed)
                    for k, v in repaired_indexed.items():
                        combined[k] = v
                    comb_missing = [i for i in range(len(evidence_list)) if i not in combined]
                    if not comb_missing and not rep_dup and not rep_oor:
                        indexed = combined
                        missing = []
                    else:
                        missing = rep_missing if rep_missing else comb_missing
                        duplicates = rep_dup if rep_dup else duplicates
                        out_of_range = rep_oor if rep_oor else out_of_range
            except Exception as exc:
                logger.warning("Targeted repair retry failed for claim '%s': %s", claim_id, exc)

        # Step 4: If STILL incomplete or invalid, raise clear exception without fabricating data
        if duplicates:
            raise MatcherParsingError(f"Duplicate evidence index(es) in matcher response: {duplicates}.")
        if out_of_range:
            raise MatcherParsingError(
                f"Out-of-range evidence index(es) in matcher response: {out_of_range}. Valid range: [0, {len(evidence_list) - 1}]."
            )
        if missing:
            raise MatcherIncompleteError(
                f"C4 evidence matcher returned incomplete index coverage after repair retry: missing indices {missing} "
                f"(received {sorted(indexed.keys())} of {len(evidence_list)} expected).",
                missing_indices=missing,
                received_indices=sorted(indexed.keys()),
            )

        return self._build_matches(indexed, claim_id, claim_text, evidence_list)

    def _validate_and_build_all(
        self,
        raw_response: dict | str,
        claim_id: str,
        claim_text: str,
        evidence_list: list[EvidenceResult],
    ) -> list[ClaimEvidenceMatch]:
        parsed = self._parse_response(raw_response, expected_count=len(evidence_list))
        raw_matches = parsed["matches"]
        indexed, missing, duplicates, out_of_range = self._index_and_validate_matches(
            raw_matches=raw_matches,
            expected_count=len(evidence_list),
        )
        if duplicates:
            raise MatcherParsingError(f"Duplicate evidence index(es) in matcher response: {duplicates}.")
        if out_of_range:
            raise MatcherParsingError(
                f"Out-of-range evidence index(es) in matcher response: {out_of_range}. Valid range: [0, {len(evidence_list) - 1}]."
            )
        if missing:
            raise MatcherIncompleteError(
                f"C4 evidence matcher returned incomplete index coverage: missing indices {missing}.",
                missing_indices=missing,
                received_indices=sorted(indexed.keys()),
            )
        return self._build_matches(indexed, claim_id, claim_text, evidence_list)

    def _match_ultra_compact_with_recovery(
        self,
        *,
        client: Any,
        raw_response: dict | str,
        claim_id: str,
        claim_text: str,
        evidence_list: list[EvidenceResult],
        formatted_evidence: str,
    ) -> list[ClaimEvidenceMatch]:
        try:
            return self._validate_and_build_all(raw_response, claim_id, claim_text, evidence_list)
        except (InvalidConfidenceError, InvalidRelationshipError, MatcherParsingError, MatcherIncompleteError) as initial_err:
            t0 = time.perf_counter()
            attempts = 0
            extra_calls = 0
            err_msg = str(initial_err)
            logger.warning(
                "Ultra-compact C4 validation failed for claim '%s' (%s). Starting bounded recovery...",
                claim_id,
                err_msg,
            )

            # Bounded Step 3: At most 1 schema-constrained ultra-compact repair call
            repair_prompt = (
                f"Claim:\n\"{claim_text}\"\n\n"
                f"Passages (0..{len(evidence_list) - 1}):\n{formatted_evidence}\n\n"
                f"REPAIR REQUIRED: Your previous JSON failed validation with error: {err_msg}\n"
                f"Return JSON {{\"m\":[{{\"i\":idx,\"r\":\"S|C|P|N|I\",\"c\":conf}}]}} for ALL indices 0..{len(evidence_list) - 1}.\n"
                f"CRITICAL: 'c' MUST be a confidence float strictly between 0.0 and 1.0 (e.g., 0.85). "
                f"NEVER set 'c' equal to the passage index 'i' (such as 2 or 2.0)."
            )
            attempts += 1
            extra_calls += 1
            try:
                repaired_raw = client.generate(
                    prompt=repair_prompt,
                    json_mode=True,
                    response_schema=_ULTRA_COMPACT_REPAIR_JSON_SCHEMA,
                    system_instruction=_ULTRA_COMPACT_SYSTEM_INSTRUCTION,
                )
                repaired_matches = self._validate_and_build_all(repaired_raw, claim_id, claim_text, evidence_list)
                self._recovery_audit_log.append({
                    "claim_id": claim_id,
                    "original_invalid_response": raw_response,
                    "validation_error": err_msg,
                    "recovery_attempt_count": attempts,
                    "recovery_method": "bounded_schema_repair",
                    "additional_llm_calls": extra_calls,
                    "additional_latency_s": round(time.perf_counter() - t0, 3),
                    "fallback_succeeded": True,
                    "final_accepted_output": [
                        {"evidence_index": m.metadata.get("evidence_index", idx), "relationship": m.relationship.value, "confidence": m.confidence}
                        for idx, m in enumerate(repaired_matches)
                    ],
                })
                return repaired_matches
            except Exception as repair_err:
                logger.warning(
                    "Bounded ultra-compact repair failed for claim '%s' (%s). Falling back to canonical compact matcher...",
                    claim_id,
                    repair_err,
                )

            # Bounded Step 4: Canonical compact matcher fallback
            compact_prompt = (
                f"Factual Claim:\n\"{claim_text}\"\n\n"
                f"Evidence Passages to evaluate ({len(evidence_list)} passages, indices 0 through {len(evidence_list) - 1}):\n"
                f"{formatted_evidence}\n\n"
                f"MANDATORY: Return a JSON object with 'matches' containing exactly {len(evidence_list)} items, "
                f"one for each index 0 through {len(evidence_list) - 1}. "
                f"Assign 'NOT_RELEVANT' to any passage that does not relate to the claim. Do not omit any index."
            )
            attempts += 1
            extra_calls += 1
            try:
                fallback_raw = client.generate(
                    prompt=compact_prompt,
                    json_mode=True,
                    response_schema=_COMPACT_MATCHER_JSON_SCHEMA,
                    system_instruction=_MATCHER_SYSTEM_INSTRUCTION,
                )
                fallback_matches = self._validate_and_build_all(fallback_raw, claim_id, claim_text, evidence_list)
                self._recovery_audit_log.append({
                    "claim_id": claim_id,
                    "original_invalid_response": raw_response,
                    "validation_error": err_msg,
                    "recovery_attempt_count": attempts,
                    "recovery_method": "canonical_compact_fallback",
                    "additional_llm_calls": extra_calls,
                    "additional_latency_s": round(time.perf_counter() - t0, 3),
                    "fallback_succeeded": True,
                    "final_accepted_output": [
                        {"evidence_index": idx, "relationship": m.relationship.value, "confidence": m.confidence}
                        for idx, m in enumerate(fallback_matches)
                    ],
                })
                return fallback_matches
            except Exception as fb_err:
                self._recovery_audit_log.append({
                    "claim_id": claim_id,
                    "original_invalid_response": raw_response,
                    "validation_error": err_msg,
                    "recovery_attempt_count": attempts,
                    "recovery_method": "canonical_compact_fallback_failed",
                    "additional_llm_calls": extra_calls,
                    "additional_latency_s": round(time.perf_counter() - t0, 3),
                    "fallback_succeeded": False,
                    "fallback_error": str(fb_err),
                })
                raise

    @staticmethod
    def _index_and_validate_matches(
        raw_matches: list[Any],
        expected_count: int,
    ) -> tuple[dict[int, dict[str, Any]], list[int], list[int], list[int]]:
        """
        Validate evidence index integrity across raw match dictionaries.

        Returns
        -------
        tuple: (indexed_dict, missing_indices, duplicate_indices, out_of_range_indices)
        """
        indexed: dict[int, dict[str, Any]] = {}
        seen_indices: list[int] = []
        duplicates: list[int] = []
        out_of_range: list[int] = []

        for item in raw_matches:
            if not isinstance(item, dict):
                raise MatcherParsingError(f"Match item must be a dictionary, got {type(item).__name__}")
            if "evidence_index" not in item:
                raise MatcherParsingError("Missing 'evidence_index' in match item.")
            idx = item["evidence_index"]
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise MatcherParsingError(f"'evidence_index' must be integer, got {type(idx).__name__}")

            if idx < 0 or idx >= expected_count:
                out_of_range.append(idx)
            elif idx in indexed:
                duplicates.append(idx)
            else:
                indexed[idx] = item
            seen_indices.append(idx)

        missing = [i for i in range(expected_count) if i not in indexed]
        return indexed, missing, duplicates, out_of_range

    def _parse_response(self, response: dict | str, expected_count: int | None = None) -> dict[str, Any]:
        """Validate JSON envelope from LLM."""
        if isinstance(response, str):
            try:
                data = json.loads(response)
            except json.JSONDecodeError as exc:
                raise MatcherParsingError(f"LLM returned invalid JSON: {response!r}") from exc
        elif isinstance(response, dict):
            data = response
        else:
            raise MatcherParsingError(f"Unexpected response type: {type(response).__name__}")

        if not isinstance(data, dict):
            raise MatcherParsingError("Expected JSON object with 'matches' key.")

        if "m" in data and "matches" not in data:
            raw_m = data["m"]
            if not isinstance(raw_m, list):
                raise MatcherParsingError(f"Expected 'm' to be a list, got {type(raw_m).__name__}")
            normalized_matches = []
            for entry in raw_m:
                if not isinstance(entry, dict):
                    raise MatcherParsingError("Ultra-compact match item must be a dictionary.")
                if "i" not in entry or "r" not in entry or "c" not in entry:
                    raise MatcherParsingError("Ultra-compact match item missing required 'i', 'r', or 'c' key.")
                r_code = str(entry["r"]).strip().upper()
                if r_code not in _ULTRA_REL_MAP:
                    raise InvalidRelationshipError(f"Invalid ultra-compact relationship code '{entry['r']}'.")
                normalized_matches.append(
                    {
                        "evidence_index": entry["i"],
                        "relationship": _ULTRA_REL_MAP[r_code],
                        "confidence": entry["c"],
                        "rationale": "",
                    }
                )
            return {"matches": normalized_matches}

        if "matches" not in data:
            raise MatcherParsingError("Missing 'matches' key in LLM response.")

        items = data["matches"]
        if not isinstance(items, list):
            raise MatcherParsingError(f"Expected 'matches' to be a list, got {type(items).__name__}")

        return data

    def _build_matches(
        self,
        indexed: dict[int, dict[str, Any]],
        claim_id: str,
        claim_text: str,
        evidence_list: list[EvidenceResult],
    ) -> list[ClaimEvidenceMatch]:
        """Validate fields, relationship labels, confidence values, and build result objects."""
        matches: list[ClaimEvidenceMatch] = []

        for i, ev in enumerate(evidence_list):
            item = indexed.get(i)
            if item is None:
                raise MatcherIncompleteError(
                    f"Missing matching result for evidence index {i}.",
                    missing_indices=[i],
                    received_indices=sorted(indexed.keys()),
                )

            rel_raw = item.get("relationship")
            if not rel_raw or not isinstance(rel_raw, str):
                raise MatcherParsingError(f"Missing or invalid 'relationship' for evidence index {i}.")

            rel_clean = rel_raw.strip().upper()
            try:
                relationship = MatchRelationship(rel_clean)
            except ValueError:
                raise InvalidRelationshipError(
                    f"Invalid relationship '{rel_raw}'. Allowed: {[r.value for r in MatchRelationship]}"
                )

            conf_val = item.get("confidence")
            if conf_val is None or isinstance(conf_val, bool) or not isinstance(conf_val, (int, float)):
                raise MatcherParsingError(f"Missing or non-numeric 'confidence' for evidence index {i}.")

            conf_float = float(conf_val)
            if not math.isfinite(conf_float) or conf_float < 0.0 or conf_float > 1.0:
                raise InvalidConfidenceError(
                    f"Confidence {conf_float} for evidence index {i} is outside valid range [0.0, 1.0]."
                )

            rationale = str(item.get("rationale") or "").strip()
            if not rationale and self.ultra_compact:
                rationale = (
                    f"Ultra-compact match: passage '{ev.doc_title or ev.source_id or ev.chunk_id}' "
                    f"assessed as {relationship.value} (confidence {conf_float:.2f})."
                )
            matched_details = [str(x) for x in item.get("matched_details", [])] if isinstance(item.get("matched_details"), list) else []
            conflicting_details = [str(x) for x in item.get("conflicting_details", [])] if isinstance(item.get("conflicting_details"), list) else []
            missing_details = [str(x) for x in item.get("missing_details", [])] if isinstance(item.get("missing_details"), list) else []

            if self.compact_schema:
                match_obj = CompactSchemaAdapter.adapt(
                    claim_id=claim_id,
                    claim_text=claim_text,
                    evidence=ev,
                    relationship=relationship,
                    confidence=conf_float,
                    rationale=rationale,
                    raw_matched=item.get("matched_details"),
                    raw_conflicting=item.get("conflicting_details"),
                    raw_missing=item.get("missing_details"),
                )
            else:
                match_obj = ClaimEvidenceMatch.from_match_assessment(
                    claim_id=claim_id,
                    claim_text=claim_text,
                    evidence=ev,
                    relationship=relationship,
                    confidence=conf_float,
                    rationale=rationale,
                    matched_details=matched_details,
                    conflicting_details=conflicting_details,
                    missing_details=missing_details,
                )
            matches.append(match_obj)

        return matches


# ── Functional APIs ───────────────────────────────────────────────────────────

_default_matcher: ClaimEvidenceMatcher | None = None


def get_claim_evidence_matcher(
    llm_client: GeminiClient | None = None,
    compact_schema: bool = False,
) -> ClaimEvidenceMatcher:
    """Return process-level singleton or configured ClaimEvidenceMatcher."""
    global _default_matcher
    if llm_client is not None or compact_schema:
        return ClaimEvidenceMatcher(llm_client=llm_client, compact_schema=compact_schema)
    if _default_matcher is None:
        _default_matcher = ClaimEvidenceMatcher()
    return _default_matcher


def match_claim_evidence(
    claim: ExtractedClaim | ClaimClassification | Claim | str,
    evidence: EvidenceResult | Sequence[EvidenceResult],
    matcher: ClaimEvidenceMatcher | None = None,
) -> list[ClaimEvidenceMatch]:
    """Compare a single claim against evidence passages."""
    m = matcher or get_claim_evidence_matcher()
    return m.match(claim=claim, evidence=evidence)


def match_claims_with_evidence_batch(
    claims_with_evidence: Mapping[ExtractedClaim | str, Sequence[EvidenceResult]]
    | Sequence[tuple[ExtractedClaim | str, Sequence[EvidenceResult]]],
    matcher: ClaimEvidenceMatcher | None = None,
) -> dict[str, list[ClaimEvidenceMatch]]:
    """
    Compare multiple claims with their respective evidence passages in batch.

    Preserves claim-to-evidence associations strictly and returns an ordered
    dictionary mapping claim_id to its corresponding list of ClaimEvidenceMatch results.
    """
    m = matcher or get_claim_evidence_matcher()
    results: dict[str, list[ClaimEvidenceMatch]] = {}

    items = (
        claims_with_evidence.items()
        if isinstance(claims_with_evidence, Mapping)
        else claims_with_evidence
    )

    for claim_obj, ev_seq in items:
        claim_id, _ = ClaimEvidenceMatcher._extract_claim_info(claim_obj)
        matches = m.match(claim=claim_obj, evidence=ev_seq)
        results[claim_id] = matches

    return results
