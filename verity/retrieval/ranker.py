"""
verity/retrieval/ranker.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
C5 – Evidence Ranking Module.

Receives claim-evidence matches from C4 and deterministically ranks evidence
passages according to their utility for claim verification.

Design principles
-----------------
- **Deterministic & Explainable**: Computes a normalized ranking score in [0.0, 1.0]
  from C4 relationship, C3 retrieval similarity, model confidence, and detail
  alignment. No additional LLM calls are made.
- **Equal Visibility for Contradictions**: High-confidence contradictory evidence
  is just as critical as supporting evidence in a verification pipeline. Both
  SUPPORTS and CONTRADICTS receive top base utility.
- **Evidence Grouping**: Provides a structured :class:`RankedEvidenceSet` that exposes
  both an overall ranked list and segregated supporting/contradicting/other groups
  to prevent disagreement from being buried.
- **Immutability & Provenance**: Preserves complete source provenance from C4 in
  shallowly immutable :class:`RankedEvidence` dataclasses.

Public API
----------
  RankedEvidence            – Immutable ranked evidence passage with score and reasons.
  RankedEvidenceSet         – Container with overall ranking and grouped subsets.
  EvidenceRankerConfig      – Configuration for component weights and thresholds.
  EvidenceRanker            – Ranking engine.
  rank_evidence()           – Rank evidence for a single claim.
  rank_evidence_batch()     – Rank evidence for multiple claims in batch.
  get_evidence_ranker()     – Process-level factory.
  RankerError               – Base exception for ranking failures.
  MismatchedClaimError      – Raised when matches have differing claim IDs.
  DuplicateEvidenceError    – Raised when duplicate evidence IDs appear for a claim.
  InvalidRankingScoreError  – Raised on non-finite or invalid numeric inputs.
  InvalidRankerConfigError  – Raised on invalid weight configurations.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

from verity.claims.matcher import ClaimEvidenceMatch, MatchRelationship

logger = logging.getLogger(__name__)


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class RankerError(Exception):
    """Base exception for evidence ranking failures."""


class MismatchedClaimError(RankerError):
    """Raised when matches passed to rank_evidence belong to different claims."""


class DuplicateEvidenceError(RankerError):
    """Raised when duplicate evidence IDs are present for the same claim."""


class InvalidRankingScoreError(RankerError):
    """Raised when similarity or confidence scores are NaN, Inf, or invalid."""


class InvalidRankerConfigError(RankerError):
    """Raised when ranker weights or settings are invalid."""


# ── Result Model ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RankedEvidence:
    """
    Shallow-immutable ranked evidence passage.

    Note: Nested collections (ranking_reasons, metadata) are standard Python
    structures. Provenance is preserved verbatim from the C4 match.

    Attributes
    ----------
    claim_id        : ID of the evaluated claim.
    evidence_id     : Unique evidence ID.
    chunk_id        : Underlying document chunk ID.
    rank            : 1-based sequential rank position (1 is highest priority).
    ranking_score   : Normalized utility score in [0.0, 1.0].
    relationship    : Semantic relationship from C4.
    similarity_score: Cosine similarity score from C3 retrieval.
    confidence      : Model confidence from C4 matching.
    ranking_reasons : Human-readable explanation of why this passage was ranked here.
    source_id       : Document identifier from sources.csv (or None).
    scheme          : Government scheme name (or None).
    doc_title       : Human-readable document title (or None).
    source_url      : Official source URL (or None).
    published_date  : Document publication date as ISO string (or None).
    effective_date  : Policy effective date as ISO string (or None).
    version_label   : Document version string (or None).
    authority_tier  : Authority tier (1-3) or None.
    start_page      : Starting page in source document (or None).
    end_page        : Ending page in source document (or None).
    source_file     : Path to the raw document file (or None).
    evidence_text   : Cleaned text passage from the document.
    metadata        : Complete provenance metadata dictionary.
    """

    claim_id: str
    evidence_id: str
    chunk_id: str
    rank: int
    ranking_score: float
    relationship: MatchRelationship
    similarity_score: float
    confidence: float
    ranking_reasons: list[str] = field(default_factory=list)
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
    evidence_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RankedEvidenceSet:
    """
    Container providing both an overall ranked evidence list and partitioned subsets.

    Attributes
    ----------
    claim_id        : ID of the claim.
    ranked_evidence : All evidence passages sorted in descending rank order.
    supporting      : Passages evaluated as SUPPORTS.
    contradicting   : Passages evaluated as CONTRADICTS.
    other           : Passages evaluated as PARTIALLY_SUPPORTS, INSUFFICIENT, or NOT_RELEVANT.
    """

    claim_id: str
    ranked_evidence: list[RankedEvidence] = field(default_factory=list)
    supporting: list[RankedEvidence] = field(default_factory=list)
    contradicting: list[RankedEvidence] = field(default_factory=list)
    other: list[RankedEvidence] = field(default_factory=list)

    def __iter__(self) -> Iterator[RankedEvidence]:
        return iter(self.ranked_evidence)

    def __len__(self) -> int:
        return len(self.ranked_evidence)

    def __getitem__(self, index: int) -> RankedEvidence:
        return self.ranked_evidence[index]


# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EvidenceRankerConfig:
    """
    Configurable weights for evidence ranking.

    Weights must be positive and sum to 1.0 (within 1e-4 tolerance).
    """

    relationship_weight: float = 0.50
    similarity_weight: float = 0.35
    detail_weight: float = 0.15

    def __post_init__(self) -> None:
        total = self.relationship_weight + self.similarity_weight + self.detail_weight
        if not math.isclose(total, 1.0, abs_tol=1e-4):
            raise InvalidRankerConfigError(
                f"Ranker weights must sum to 1.0, got {total:.4f} "
                f"(rel={self.relationship_weight}, sim={self.similarity_weight}, detail={self.detail_weight})"
            )
        for name, val in [
            ("relationship_weight", self.relationship_weight),
            ("similarity_weight", self.similarity_weight),
            ("detail_weight", self.detail_weight),
        ]:
            if val < 0.0:
                raise InvalidRankerConfigError(f"{name} must be non-negative, got {val}")


# Base relationship utilities (both SUPPORTS and CONTRADICTS are top priority)
_RELATIONSHIP_BASE_UTILITY: dict[MatchRelationship, float] = {
    MatchRelationship.SUPPORTS: 1.00,
    MatchRelationship.CONTRADICTS: 1.00,
    MatchRelationship.PARTIALLY_SUPPORTS: 0.70,
    MatchRelationship.INSUFFICIENT_EVIDENCE: 0.35,
    MatchRelationship.NOT_RELEVANT: 0.05,
}


# ── Ranking Engine ────────────────────────────────────────────────────────────

class EvidenceRanker:
    """
    Deterministic evidence ranker evaluating relationship, similarity, and detail alignment.

    Parameters
    ----------
    config : Optional EvidenceRankerConfig.
    """

    def __init__(self, config: EvidenceRankerConfig | None = None) -> None:
        self.config = config or EvidenceRankerConfig()

    def rank_evidence(
        self,
        matches: Sequence[ClaimEvidenceMatch],
    ) -> RankedEvidenceSet:
        """
        Rank a sequence of C4 ClaimEvidenceMatch results for a single claim.

        Parameters
        ----------
        matches : Sequence of ClaimEvidenceMatch objects (must all share the same claim_id).

        Returns
        -------
        RankedEvidenceSet : Grouped and ranked evidence results.

        Raises
        ------
        MismatchedClaimError      : If matches have differing claim_id values.
        DuplicateEvidenceError    : If duplicate evidence_ids are present for the claim.
        InvalidRankingScoreError  : If similarity or confidence scores are non-finite.
        """
        if not matches:
            return RankedEvidenceSet(claim_id="")

        # 1. Validation
        claim_id = matches[0].claim_id
        seen_evidence_ids: set[str] = set()

        for match in matches:
            if match.claim_id != claim_id:
                raise MismatchedClaimError(
                    f"Mismatched claim IDs in batch: expected '{claim_id}', found '{match.claim_id}'."
                )

            if match.evidence_id in seen_evidence_ids:
                raise DuplicateEvidenceError(
                    f"Duplicate evidence ID '{match.evidence_id}' found for claim '{claim_id}'."
                )
            seen_evidence_ids.add(match.evidence_id)

            # Validate numerical properties
            sim = match.similarity_score
            if not isinstance(sim, (int, float)) or not math.isfinite(sim):
                raise InvalidRankingScoreError(f"Invalid similarity_score {sim!r} for evidence '{match.evidence_id}'.")

            conf = match.confidence
            if not isinstance(conf, (int, float)) or not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
                raise InvalidRankingScoreError(f"Invalid confidence {conf!r} for evidence '{match.evidence_id}'.")

        # 2. Score computation and explanation generation
        scored_items: list[tuple[float, float, float, str, ClaimEvidenceMatch, list[str]]] = []

        for match in matches:
            score, reasons = self._compute_score_and_reasons(match)
            # Tuple for sorting: (-score, -confidence, -sim, evidence_id)
            # This guarantees deterministic tie-breaking by evidence_id ascending
            scored_items.append((
                score,
                match.confidence,
                match.similarity_score,
                match.evidence_id,
                match,
                reasons,
            ))

        # 3. Deterministic sorting
        scored_items.sort(
            key=lambda item: (-item[0], -item[1], -item[2], item[3])
        )

        # 4. Construct RankedEvidence instances
        all_ranked: list[RankedEvidence] = []
        supporting: list[RankedEvidence] = []
        contradicting: list[RankedEvidence] = []
        other: list[RankedEvidence] = []

        for rank_idx, (score, _, _, _, match, reasons) in enumerate(scored_items, start=1):
            ranked_item = RankedEvidence(
                claim_id=match.claim_id,
                evidence_id=match.evidence_id,
                chunk_id=match.chunk_id,
                rank=rank_idx,
                ranking_score=score,
                relationship=match.relationship,
                similarity_score=match.similarity_score,
                confidence=match.confidence,
                ranking_reasons=reasons,
                source_id=match.source_id,
                scheme=match.scheme,
                doc_title=match.doc_title,
                source_url=match.source_url,
                published_date=match.published_date,
                effective_date=match.effective_date,
                version_label=match.version_label,
                authority_tier=match.authority_tier,
                start_page=match.start_page,
                end_page=match.end_page,
                source_file=match.source_file,
                evidence_text=match.evidence_text,
                metadata=dict(match.metadata or {}),
            )
            all_ranked.append(ranked_item)

            if match.relationship == MatchRelationship.SUPPORTS:
                supporting.append(ranked_item)
            elif match.relationship == MatchRelationship.CONTRADICTS:
                contradicting.append(ranked_item)
            else:
                other.append(ranked_item)

        logger.info(
            "Ranked %d evidence passages for claim '%s' (%d supporting, %d contradicting, %d other).",
            len(all_ranked),
            claim_id,
            len(supporting),
            len(contradicting),
            len(other),
        )

        return RankedEvidenceSet(
            claim_id=claim_id,
            ranked_evidence=all_ranked,
            supporting=supporting,
            contradicting=contradicting,
            other=other,
        )

    def rank_evidence_batch(
        self,
        batch_matches: Mapping[str, Sequence[ClaimEvidenceMatch]]
        | Sequence[tuple[str, Sequence[ClaimEvidenceMatch]]],
    ) -> dict[str, RankedEvidenceSet]:
        """
        Rank evidence across multiple claims in batch while preserving claim isolation.

        Parameters
        ----------
        batch_matches : Mapping of claim_id -> matches or sequence of (claim_id, matches).

        Returns
        -------
        dict[str, RankedEvidenceSet] : Preserves input claim order and mapping.
        """
        results: dict[str, RankedEvidenceSet] = {}
        items = (
            batch_matches.items()
            if isinstance(batch_matches, Mapping)
            else batch_matches
        )

        for claim_id, matches_seq in items:
            if not matches_seq:
                results[claim_id] = RankedEvidenceSet(claim_id=claim_id)
            else:
                results[claim_id] = self.rank_evidence(matches_seq)

        return results

    def _compute_score_and_reasons(
        self,
        match: ClaimEvidenceMatch,
    ) -> tuple[float, list[str]]:
        """Compute the composite ranking score in [0.0, 1.0] and generate explanation strings."""
        reasons: list[str] = []

        # 1. Relationship component
        base_utility = _RELATIONSHIP_BASE_UTILITY.get(match.relationship, 0.10)
        # Scaled by model confidence
        s_rel = base_utility * match.confidence

        if match.relationship == MatchRelationship.SUPPORTS:
            reasons.append(f"Directly supports the central claim with confidence {match.confidence:.2f}.")
        elif match.relationship == MatchRelationship.CONTRADICTS:
            reasons.append(
                f"Directly contradicts the claim with {len(match.conflicting_details)} conflicting element(s)."
            )
        elif match.relationship == MatchRelationship.PARTIALLY_SUPPORTS:
            reasons.append(
                f"Partially supports the claim ({len(match.matched_details)} matched element(s)), but omits material details."
            )
        elif match.relationship == MatchRelationship.INSUFFICIENT_EVIDENCE:
            reasons.append("Insufficient detail to establish a factual relationship.")
        elif match.relationship == MatchRelationship.NOT_RELEVANT:
            reasons.append("Not relevant to the subject matter of the claim.")

        # 2. Similarity component (clamped to [0.0, 1.0])
        s_sim = max(0.0, min(1.0, float(match.similarity_score)))
        if s_sim >= 0.80:
            reasons.append(f"Strong semantic retrieval similarity ({s_sim:.2f}).")
        elif s_sim < 0.40:
            reasons.append(f"Low semantic retrieval similarity ({s_sim:.2f}).")

        # 3. Detail alignment component
        matched_count = len(match.matched_details)
        conflict_count = len(match.conflicting_details)
        missing_count = len(match.missing_details)

        if match.relationship == MatchRelationship.SUPPORTS:
            matched_contrib = min(matched_count * 0.25, 0.50)
            missing_penalty = min(missing_count * 0.15, 0.30)
            s_detail = max(0.0, min(1.0, 0.50 + matched_contrib - missing_penalty))
        elif match.relationship == MatchRelationship.CONTRADICTS:
            conflict_contrib = min(conflict_count * 0.25, 0.50)
            s_detail = max(0.0, min(1.0, 0.50 + conflict_contrib))
        elif match.relationship == MatchRelationship.PARTIALLY_SUPPORTS:
            matched_contrib = min(matched_count * 0.20, 0.40)
            missing_penalty = min(missing_count * 0.15, 0.30)
            s_detail = max(0.0, min(1.0, 0.40 + matched_contrib - missing_penalty))
        else:
            s_detail = 0.10

        if matched_count > 0:
            reasons.append(f"Contains {matched_count} explicitly matching detail(s): {', '.join(match.matched_details[:2])}.")
        if conflict_count > 0:
            reasons.append(f"Contains {conflict_count} conflicting detail(s): {', '.join(match.conflicting_details[:2])}.")
        if missing_count > 0 and match.relationship in (MatchRelationship.SUPPORTS, MatchRelationship.PARTIALLY_SUPPORTS):
            reasons.append(f"Omits detail(s): {', '.join(match.missing_details[:2])}.")

        # 4. Composite weighted score
        raw_score = (
            self.config.relationship_weight * s_rel
            + self.config.similarity_weight * s_sim
            + self.config.detail_weight * s_detail
        )
        final_score = round(max(0.0, min(1.0, raw_score)), 4)

        return final_score, reasons


# ── Functional APIs ───────────────────────────────────────────────────────────

_default_ranker: EvidenceRanker | None = None


def get_evidence_ranker(config: EvidenceRankerConfig | None = None) -> EvidenceRanker:
    """Return process-level singleton or configured EvidenceRanker instance."""
    global _default_ranker
    if config is not None:
        return EvidenceRanker(config=config)
    if _default_ranker is None:
        _default_ranker = EvidenceRanker()
    return _default_ranker


def rank_evidence(
    matches: Sequence[ClaimEvidenceMatch],
    config: EvidenceRankerConfig | None = None,
    ranker: EvidenceRanker | None = None,
) -> RankedEvidenceSet:
    """Rank a sequence of C4 ClaimEvidenceMatch results for a single claim."""
    r = ranker or get_evidence_ranker(config=config)
    return r.rank_evidence(matches)


def rank_evidence_batch(
    batch_matches: Mapping[str, Sequence[ClaimEvidenceMatch]]
    | Sequence[tuple[str, Sequence[ClaimEvidenceMatch]]],
    config: EvidenceRankerConfig | None = None,
    ranker: EvidenceRanker | None = None,
) -> dict[str, RankedEvidenceSet]:
    """Rank evidence for multiple claims in batch preserving claim isolation."""
    r = ranker or get_evidence_ranker(config=config)
    return r.rank_evidence_batch(batch_matches)
