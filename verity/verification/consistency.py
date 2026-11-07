"""
verity/verification/consistency.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
D2 – Numerical and Rule-Based Consistency Verification: Comparison Engine.

Compares factual elements (monetary values, percentages, dates, durations,
quantities, and polarities) extracted from a claim against its official evidence passage.

Design Principles
-----------------
- **Deterministic & Explainable**: Pure rule-based comparison; zero LLM calls or model downloads.
- **Context-Aware Pairing**: Prevents spurious comparisons between unrelated numbers
  (e.g., an annual benefit amount is not compared with an income ceiling).
- **Graceful Handling of Missing Information**: Missing values produce CLAIM_VALUE_NOT_FOUND
  or EVIDENCE_VALUE_NOT_FOUND rather than false contradictions.
- **Ambiguity Guard**: When context cannot establish a safe pairing, returns AMBIGUOUS.
- **Provenance Preservation**: Retains C5 evidence IDs, chunk IDs, rankings, and source document metadata.
- **Non-Verdict Summary**: Overall status summarizes rule-based consistency findings only;
  it never issues a final factual truth verdict.

Public API
----------
  ComparisonStatus         – Enum of comparison outcomes (MATCH, MISMATCH, etc.).
  FactComparison           – Immutable comparison record for a single fact pair.
  ConsistencyResult        – Container summarizing all fact comparisons for a claim-evidence pair.
  ConsistencyChecker       – Consistency comparison engine.
  check_consistency        – Compare a single claim and evidence item.
  check_consistency_batch  – Batch compare multiple claim-evidence pairs.
  get_consistency_checker  – Process-level singleton factory.
  FactComparisonError      – Raised on comparison engine failures.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from verity.verification.fact_extractor import (
    ConsistencyError,
    Fact,
    FactExtractor,
    FactType,
    InvalidFactInputError,
    extract_facts,
)
from verity.verification.fact_normalizer import (
    FactNormalizer,
    normalize_fact,
)

if TYPE_CHECKING:
    from verity.claims.extractor import ExtractedClaim
    from verity.claims.matcher import ClaimEvidenceMatch
    from verity.retrieval.ranker import RankedEvidence, RankedEvidenceSet
    from verity.schemas import Claim

logger = logging.getLogger(__name__)


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class FactComparisonError(ConsistencyError):
    """Raised when fact comparison fails unexpectedly."""


# ── Comparison Status Enum ────────────────────────────────────────────────────

class ComparisonStatus(str, Enum):
    """
    Outcome of comparing a claim fact against an evidence fact.
    """

    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    CLAIM_VALUE_NOT_FOUND = "CLAIM_VALUE_NOT_FOUND"
    EVIDENCE_VALUE_NOT_FOUND = "EVIDENCE_VALUE_NOT_FOUND"
    AMBIGUOUS = "AMBIGUOUS"
    NOT_APPLICABLE = "NOT_APPLICABLE"


# ── Data Models ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FactComparison:
    """
    Immutable record of a comparison between a claim fact and an evidence fact.

    Attributes
    ----------
    comparison_id   : Unique identifier for this comparison.
    claim_id        : ID of the evaluated claim.
    evidence_id     : ID of the evaluated evidence passage.
    claim_fact      : Extracted Fact from the claim (or None if missing).
    evidence_fact   : Extracted Fact from the evidence (or None if missing).
    comparison_type : Type of fact being compared (FactType name or string).
    status          : Outcome status (:class:`ComparisonStatus`).
    explanation     : Human-readable explanation of the comparison result.
    metadata        : Additional context or provenance metadata.
    """

    comparison_id: str
    claim_id: str
    evidence_id: str
    claim_fact: Fact | None
    evidence_fact: Fact | None
    comparison_type: str
    status: ComparisonStatus
    explanation: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a standard dictionary."""
        return {
            "comparison_id": self.comparison_id,
            "claim_id": self.claim_id,
            "evidence_id": self.evidence_id,
            "claim_fact": self.claim_fact.to_dict() if self.claim_fact else None,
            "evidence_fact": self.evidence_fact.to_dict() if self.evidence_fact else None,
            "comparison_type": self.comparison_type,
            "status": self.status.value,
            "explanation": self.explanation,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ConsistencyResult:
    """
    Summary of rule-based consistency verification between a claim and an evidence passage.

    Attributes
    ----------
    claim_id         : ID of the evaluated claim.
    evidence_id      : ID of the evaluated evidence passage.
    comparisons      : List of individual fact comparisons.
    matched_count    : Count of MATCH outcomes.
    mismatched_count : Count of MISMATCH outcomes.
    ambiguous_count  : Count of AMBIGUOUS outcomes.
    missing_count    : Count of CLAIM_VALUE_NOT_FOUND and EVIDENCE_VALUE_NOT_FOUND outcomes.
    overall_status   : Summary status ('CONSISTENT', 'INCONSISTENT', 'PARTIALLY_CONSISTENT',
                       'AMBIGUOUS', 'INCOMPLETE', 'NO_FACTS').
    metadata         : Preserved provenance, ranking, and chunk metadata.
    """

    claim_id: str
    evidence_id: str
    comparisons: list[FactComparison]
    matched_count: int
    mismatched_count: int
    ambiguous_count: int
    missing_count: int
    overall_status: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a standard dictionary."""
        return {
            "claim_id": self.claim_id,
            "evidence_id": self.evidence_id,
            "comparisons": [c.to_dict() for c in self.comparisons],
            "matched_count": self.matched_count,
            "mismatched_count": self.mismatched_count,
            "ambiguous_count": self.ambiguous_count,
            "missing_count": self.missing_count,
            "overall_status": self.overall_status,
            "metadata": dict(self.metadata),
        }


# ── Context Similarity & Stopwords ────────────────────────────────────────────

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "for", "with", "on", "at",
    "by", "from", "as", "is", "was", "are", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "shall", "will", "would", "should",
    "can", "could", "may", "might", "must", "it", "its", "that", "this", "these",
    "those", "which", "who", "whom", "whose", "what", "where", "when", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
}

_FREQUENCY_SYNONYMS = {
    "annual": "annually",
    "annually": "annually",
    "yearly": "annually",
    "year": "annually",
    "p.a.": "annually",
    "per year": "annually",
    "monthly": "monthly",
    "per month": "monthly",
    "month": "monthly",
    "p.m.": "monthly",
}


def _tokenize_context(ctx: str) -> set[str]:
    """Extract lowercased alphanumeric context keywords."""
    words = re.findall(r'[a-zA-Z0-9]+', ctx.lower())
    token_set: set[str] = set()
    for w in words:
        if w not in _STOPWORDS:
            # Normalize frequency synonyms
            token_set.add(_FREQUENCY_SYNONYMS.get(w, w))
    return token_set


def _context_similarity(ctx1: str, ctx2: str) -> float:
    """Compute Jaccard similarity over informative context keywords."""
    tokens1 = _tokenize_context(ctx1)
    tokens2 = _tokenize_context(ctx2)
    if not tokens1 or not tokens2:
        return 0.0
    intersection = tokens1.intersection(tokens2)
    union = tokens1.union(tokens2)
    return len(intersection) / len(union)


# ── Consistency Checker Engine ────────────────────────────────────────────────

class ConsistencyChecker:
    """
    Compares facts extracted from claims and evidence passages.
    """

    def __init__(
        self,
        extractor: FactExtractor | None = None,
        normalizer: FactNormalizer | None = None,
    ) -> None:
        self.extractor = extractor or FactExtractor()
        self.normalizer = normalizer or FactNormalizer()

    def check(
        self,
        claim: Any,
        evidence: Any,
    ) -> ConsistencyResult:
        """
        Check numerical and rule-based consistency between a claim and an evidence passage.

        Parameters
        ----------
        claim    : Claim model, ExtractedClaim, or plain text string.
        evidence : RankedEvidence, ClaimEvidenceMatch, or plain text string.

        Returns
        -------
        ConsistencyResult
            Detailed findings for all compared facts.
        """
        claim_id, claim_text = self._extract_claim_info(claim)
        evidence_id, chunk_id, evidence_text, meta = self._extract_evidence_info(evidence)

        if not isinstance(claim_text, str) or not claim_text.strip():
            raise InvalidFactInputError(f"Claim text must be a non-empty string, got: {claim!r}")
        if not isinstance(evidence_text, str) or not evidence_text.strip():
            raise InvalidFactInputError(f"Evidence text must be a non-empty string, got: {evidence!r}")

        # Extract facts from both sides
        claim_facts = self.extractor.extract(claim_text)
        evidence_facts = self.extractor.extract(evidence_text)

        comparisons: list[FactComparison] = []
        used_evidence_ids: set[str] = set()
        comp_idx = 0

        # Pair each claim fact with the best compatible evidence fact
        for c_fact in claim_facts:
            comp_idx += 1
            cid = f"comp-{comp_idx}"

            candidate_matches = self._find_candidates(c_fact, evidence_facts, used_evidence_ids)

            if not candidate_matches:
                # No compatible evidence fact found
                comparisons.append(
                    FactComparison(
                        comparison_id=cid,
                        claim_id=claim_id,
                        evidence_id=evidence_id,
                        claim_fact=c_fact,
                        evidence_fact=None,
                        comparison_type=c_fact.fact_type.value,
                        status=ComparisonStatus.CLAIM_VALUE_NOT_FOUND,
                        explanation=(
                            f"Claim specifies {c_fact.fact_type.value} '{c_fact.original_text}', "
                            f"but no corresponding fact was found in the evidence."
                        ),
                        metadata={"claim_fact_id": c_fact.fact_id},
                    )
                )
                continue

            # If candidates found, score them by context similarity
            scored_candidates: list[tuple[float, Fact]] = []
            for e_cand in candidate_matches:
                sim = _context_similarity(c_fact.context_text, e_cand.context_text)
                scored_candidates.append((sim, e_cand))

            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            best_sim, best_e_fact = scored_candidates[0]

            # Context ambiguity check: if multiple candidates of the same type exist
            # and top two have identical low or non-discriminating similarity scores
            if len(scored_candidates) > 1:
                second_sim, _ = scored_candidates[1]
                if abs(best_sim - second_sim) < 1e-4 and best_sim == 0.0:
                    comparisons.append(
                        FactComparison(
                            comparison_id=cid,
                            claim_id=claim_id,
                            evidence_id=evidence_id,
                            claim_fact=c_fact,
                            evidence_fact=best_e_fact,
                            comparison_type=c_fact.fact_type.value,
                            status=ComparisonStatus.AMBIGUOUS,
                            explanation=(
                                f"Multiple candidate evidence facts found for {c_fact.original_text}, "
                                f"but surrounding context is too ambiguous to determine the correct pairing."
                            ),
                            metadata={"claim_fact_id": c_fact.fact_id},
                        )
                    )
                    used_evidence_ids.add(best_e_fact.fact_id)
                    continue

            # Compare the paired facts
            status, explanation = self._compare_facts(c_fact, best_e_fact)
            used_evidence_ids.add(best_e_fact.fact_id)

            comparisons.append(
                FactComparison(
                    comparison_id=cid,
                    claim_id=claim_id,
                    evidence_id=evidence_id,
                    claim_fact=c_fact,
                    evidence_fact=best_e_fact,
                    comparison_type=c_fact.fact_type.value,
                    status=status,
                    explanation=explanation,
                    metadata={
                        "claim_fact_id": c_fact.fact_id,
                        "evidence_fact_id": best_e_fact.fact_id,
                        "context_similarity": round(best_sim, 4),
                    },
                )
            )

        # Unpaired evidence facts
        for e_fact in evidence_facts:
            if e_fact.fact_id not in used_evidence_ids:
                comp_idx += 1
                comparisons.append(
                    FactComparison(
                        comparison_id=f"comp-{comp_idx}",
                        claim_id=claim_id,
                        evidence_id=evidence_id,
                        claim_fact=None,
                        evidence_fact=e_fact,
                        comparison_type=e_fact.fact_type.value,
                        status=ComparisonStatus.EVIDENCE_VALUE_NOT_FOUND,
                        explanation=(
                            f"Evidence specifies {e_fact.fact_type.value} '{e_fact.original_text}', "
                            f"which is not mentioned in the claim."
                        ),
                        metadata={"evidence_fact_id": e_fact.fact_id},
                    )
                )

        # Compute summary metrics
        matched = sum(1 for c in comparisons if c.status == ComparisonStatus.MATCH)
        mismatched = sum(1 for c in comparisons if c.status == ComparisonStatus.MISMATCH)
        ambiguous = sum(1 for c in comparisons if c.status == ComparisonStatus.AMBIGUOUS)
        claim_missing = sum(1 for c in comparisons if c.status == ComparisonStatus.CLAIM_VALUE_NOT_FOUND)
        evidence_missing = sum(1 for c in comparisons if c.status == ComparisonStatus.EVIDENCE_VALUE_NOT_FOUND)
        missing = claim_missing + evidence_missing

        overall = self._compute_overall_status(
            matched=matched,
            mismatched=mismatched,
            ambiguous=ambiguous,
            claim_missing=claim_missing,
            evidence_missing=evidence_missing,
            total_comparisons=len(comparisons),
        )

        return ConsistencyResult(
            claim_id=claim_id,
            evidence_id=evidence_id,
            comparisons=comparisons,
            matched_count=matched,
            mismatched_count=mismatched,
            ambiguous_count=ambiguous,
            missing_count=missing,
            overall_status=overall,
            metadata=meta,
        )

    # ── Candidate Finding & Filtering ─────────────────────────────────────────

    def _find_candidates(
        self,
        claim_fact: Fact,
        evidence_facts: Sequence[Fact],
        used_ids: set[str],
    ) -> list[Fact]:
        """
        Find candidate evidence facts that are strictly compatible in type and unit/domain.
        """
        candidates: list[Fact] = []

        for e_fact in evidence_facts:
            if e_fact.fact_id in used_ids:
                continue

            # Must match FactType
            if e_fact.fact_type != claim_fact.fact_type:
                continue

            # Type-specific unit/domain compatibility
            if claim_fact.fact_type == FactType.QUANTITY:
                # Quantity nouns must match (e.g. installment vs installment)
                if claim_fact.normalized_unit != e_fact.normalized_unit:
                    continue

            elif claim_fact.fact_type == FactType.DURATION:
                # Durations must have convertible units
                if not self._are_duration_units_compatible(
                    claim_fact.normalized_unit, e_fact.normalized_unit
                ):
                    continue

            elif claim_fact.fact_type == FactType.POLARITY:
                # Polarity predicate must match (e.g. both about eligibility)
                if claim_fact.normalized_unit != e_fact.normalized_unit:
                    continue

            candidates.append(e_fact)

        return candidates

    def _are_duration_units_compatible(self, u1: str | None, u2: str | None) -> bool:
        if not u1 or not u2:
            return False
        if u1 == u2:
            return True
        # Allow year and month conversion (1 year = 12 months)
        if {u1, u2} == {"year", "month"}:
            return True
        return False

    # ── Fact Comparison Rules ─────────────────────────────────────────────────

    def _compare_facts(self, c: Fact, e: Fact) -> tuple[ComparisonStatus, str]:
        """
        Execute deterministic value and rule comparison between two paired facts.
        """
        # 1. Currency
        if c.fact_type == FactType.CURRENCY:
            return self._compare_currency(c, e)

        # 2. Percentage
        elif c.fact_type == FactType.PERCENTAGE:
            return self._compare_percentage(c, e)

        # 3. Date
        elif c.fact_type == FactType.DATE:
            return self._compare_date(c, e)

        # 4. Year
        elif c.fact_type == FactType.YEAR:
            return self._compare_year(c, e)

        # 5. Duration
        elif c.fact_type == FactType.DURATION:
            return self._compare_duration(c, e)

        # 6. Quantity
        elif c.fact_type == FactType.QUANTITY:
            return self._compare_quantity(c, e)

        # 7. Polarity
        elif c.fact_type == FactType.POLARITY:
            return self._compare_polarity(c, e)

        return ComparisonStatus.NOT_APPLICABLE, "Unsupported fact type for comparison."

    def _compare_currency(self, c: Fact, e: Fact) -> tuple[ComparisonStatus, str]:
        cv, ev = c.normalized_value, e.normalized_value
        if cv is None or ev is None:
            return ComparisonStatus.AMBIGUOUS, "Cannot normalize monetary values for comparison."

        if math.isclose(float(cv), float(ev), rel_tol=1e-4):
            return (
                ComparisonStatus.MATCH,
                f"Monetary amounts match: {c.original_text} agrees with {e.original_text} ({cv:,.2f} INR).",
            )
        return (
            ComparisonStatus.MISMATCH,
            f"Monetary amounts conflict: claim states {c.original_text} ({cv:,.2f} INR), "
            f"but evidence states {e.original_text} ({ev:,.2f} INR).",
        )

    def _compare_percentage(self, c: Fact, e: Fact) -> tuple[ComparisonStatus, str]:
        cv, ev = c.normalized_value, e.normalized_value
        if cv is None or ev is None:
            return ComparisonStatus.AMBIGUOUS, "Cannot normalize percentage values for comparison."

        if math.isclose(float(cv), float(ev), rel_tol=1e-4):
            return (
                ComparisonStatus.MATCH,
                f"Percentages match: {c.original_text} agrees with {e.original_text} ({cv}%).",
            )
        return (
            ComparisonStatus.MISMATCH,
            f"Percentages conflict: claim states {c.original_text} ({cv}%), "
            f"but evidence states {e.original_text} ({ev}%).",
        )

    def _compare_date(self, c: Fact, e: Fact) -> tuple[ComparisonStatus, str]:
        cv, ev = c.normalized_value, e.normalized_value
        if not cv or not ev or c.metadata.get("ambiguous_date") or e.metadata.get("ambiguous_date"):
            return (
                ComparisonStatus.AMBIGUOUS,
                f"Date format is ambiguous or incomplete between '{c.original_text}' and '{e.original_text}'.",
            )

        if str(cv) == str(ev):
            return (
                ComparisonStatus.MATCH,
                f"Dates match: {c.original_text} agrees with {e.original_text} ({cv}).",
            )
        return (
            ComparisonStatus.MISMATCH,
            f"Dates conflict: claim states {c.original_text} ({cv}), "
            f"but evidence states {e.original_text} ({ev}).",
        )

    def _compare_year(self, c: Fact, e: Fact) -> tuple[ComparisonStatus, str]:
        cv, ev = c.normalized_value, e.normalized_value
        if cv is None or ev is None:
            return ComparisonStatus.AMBIGUOUS, "Cannot parse year values for comparison."

        if cv == ev:
            return (
                ComparisonStatus.MATCH,
                f"Years match: {c.original_text} agrees with {e.original_text} ({cv}).",
            )
        return (
            ComparisonStatus.MISMATCH,
            f"Years conflict: claim states {c.original_text} ({cv}), "
            f"but evidence states {e.original_text} ({ev}).",
        )

    def _compare_duration(self, c: Fact, e: Fact) -> tuple[ComparisonStatus, str]:
        cv, ev = c.normalized_value, e.normalized_value
        cu, eu = c.normalized_unit, e.normalized_unit
        if cv is None or ev is None or not cu or not eu:
            return ComparisonStatus.AMBIGUOUS, "Cannot normalize duration values for comparison."

        # Identical units
        if cu == eu:
            if math.isclose(float(cv), float(ev), rel_tol=1e-4):
                return (
                    ComparisonStatus.MATCH,
                    f"Durations match: {c.original_text} agrees with {e.original_text} ({cv} {cu}).",
                )
            return (
                ComparisonStatus.MISMATCH,
                f"Durations conflict: claim states {c.original_text} ({cv} {cu}), "
                f"but evidence states {e.original_text} ({ev} {eu}).",
            )

        # Cross-unit conversion: year and month
        if cu == "year" and eu == "month":
            if math.isclose(float(cv) * 12.0, float(ev), rel_tol=1e-4):
                return (
                    ComparisonStatus.MATCH,
                    f"Durations match with unit conversion: {c.original_text} ({cv} years) "
                    f"equals {e.original_text} ({ev} months).",
                )
            return (
                ComparisonStatus.MISMATCH,
                f"Durations conflict: {c.original_text} ({cv} years = {cv * 12:.0f} months) "
                f"does not match {e.original_text} ({ev} months).",
            )
        elif cu == "month" and eu == "year":
            if math.isclose(float(ev) * 12.0, float(cv), rel_tol=1e-4):
                return (
                    ComparisonStatus.MATCH,
                    f"Durations match with unit conversion: {c.original_text} ({cv} months) "
                    f"equals {e.original_text} ({ev} years).",
                )
            return (
                ComparisonStatus.MISMATCH,
                f"Durations conflict: {c.original_text} ({cv} months) "
                f"does not match {e.original_text} ({ev} years = {ev * 12:.0f} months).",
            )

        return (
            ComparisonStatus.AMBIGUOUS,
            f"Duration units '{cu}' and '{eu}' cannot be safely converted.",
        )

    def _compare_quantity(self, c: Fact, e: Fact) -> tuple[ComparisonStatus, str]:
        cv, ev = c.normalized_value, e.normalized_value
        cu, eu = c.normalized_unit, e.normalized_unit
        if cv is None or ev is None:
            return ComparisonStatus.AMBIGUOUS, "Cannot normalize quantity values for comparison."

        if cu != eu:
            return (
                ComparisonStatus.NOT_APPLICABLE,
                f"Incompatible quantity nouns: '{cu}' vs '{eu}'.",
            )

        if math.isclose(float(cv), float(ev), rel_tol=1e-4):
            return (
                ComparisonStatus.MATCH,
                f"Quantities match: {c.original_text} agrees with {e.original_text} ({cv:g} {cu}).",
            )
        return (
            ComparisonStatus.MISMATCH,
            f"Quantities conflict: claim states {c.original_text} ({cv:g} {cu}), "
            f"but evidence states {e.original_text} ({ev:g} {eu}).",
        )

    def _compare_polarity(self, c: Fact, e: Fact) -> tuple[ComparisonStatus, str]:
        cp, ep = c.polarity, e.polarity
        pred = c.normalized_unit or "policy condition"

        if cp is None or ep is None:
            return ComparisonStatus.AMBIGUOUS, "Cannot determine polarity for comparison."

        if cp == ep:
            state = "affirmative" if cp else "negative"
            return (
                ComparisonStatus.MATCH,
                f"Polarity matches for '{pred}': both claim and evidence are {state} "
                f"('{c.original_text}' vs '{e.original_text}').",
            )
        return (
            ComparisonStatus.MISMATCH,
            f"Polarity conflict for '{pred}': claim states '{c.original_text}' (polarity={cp}), "
            f"but evidence states '{e.original_text}' (polarity={ep}).",
        )

    # ── Overall Status Calculation ────────────────────────────────────────────

    def _compute_overall_status(
        self,
        matched: int,
        mismatched: int,
        ambiguous: int,
        claim_missing: int,
        evidence_missing: int,
        total_comparisons: int,
    ) -> str:
        if total_comparisons == 0:
            return "NO_FACTS"
        if mismatched > 0:
            return "INCONSISTENT"
        if matched > 0 and claim_missing == 0 and ambiguous == 0:
            return "CONSISTENT"
        if matched > 0:
            return "PARTIALLY_CONSISTENT"
        if ambiguous > 0:
            return "AMBIGUOUS"
        if claim_missing > 0:
            return "INCOMPLETE"
        if evidence_missing > 0 and matched == 0:
            return "UNMATCHED_EVIDENCE"
        return "NO_FACTS"

    # ── Helpers for Input Adapters ─────────────────────────────────────────────

    def _extract_claim_info(self, claim: Any) -> tuple[str, str]:
        if isinstance(claim, str):
            return ("", claim)
        text = getattr(claim, "claim_text", None) or getattr(claim, "text", "")
        cid = getattr(claim, "claim_id", None) or getattr(claim, "id", "")
        return (str(cid), str(text))

    def _extract_evidence_info(self, evidence: Any) -> tuple[str, str, str, dict[str, Any]]:
        if isinstance(evidence, str):
            return ("", "", evidence, {})

        text = getattr(evidence, "evidence_text", None) or getattr(evidence, "text", "")
        eid = getattr(evidence, "evidence_id", None) or getattr(evidence, "id", "")
        kid = getattr(evidence, "chunk_id", None) or ""

        # Provenance metadata
        meta = dict(getattr(evidence, "metadata", {}))
        for key in (
            "rank",
            "ranking_score",
            "relationship",
            "similarity_score",
            "confidence",
            "source_id",
            "scheme",
            "doc_title",
            "source_url",
            "published_date",
            "effective_date",
            "version_label",
            "authority_tier",
            "start_page",
            "end_page",
            "source_file",
        ):
            val = getattr(evidence, key, None)
            if val is not None and key not in meta:
                meta[key] = val

        return (str(eid), str(kid), str(text), meta)


# ── Global Singleton & Convenience Functions ──────────────────────────────────

_DEFAULT_CHECKER: ConsistencyChecker | None = None


def get_consistency_checker(reset: bool = False) -> ConsistencyChecker:
    """Return the singleton ConsistencyChecker instance."""
    global _DEFAULT_CHECKER
    if reset or _DEFAULT_CHECKER is None:
        _DEFAULT_CHECKER = ConsistencyChecker()
    return _DEFAULT_CHECKER


def check_consistency(
    claim: Any,
    evidence: Any,
    checker: ConsistencyChecker | None = None,
) -> ConsistencyResult:
    """
    Convenience function to compare factual consistency between a claim and evidence.
    """
    c = checker or get_consistency_checker()
    return c.check(claim=claim, evidence=evidence)


def check_consistency_batch(
    items: Sequence[tuple[Any, Any]],
    checker: ConsistencyChecker | None = None,
) -> list[ConsistencyResult]:
    """
    Convenience function to compare factual consistency for multiple (claim, evidence) pairs.
    """
    c = checker or get_consistency_checker()
    return [c.check(claim=claim, evidence=evidence) for claim, evidence in items]
