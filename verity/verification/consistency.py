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
    "per quarter": "quarterly",
    "quarterly": "quarterly",
    "quarter": "quarterly",
    "per month": "monthly",
    "month": "monthly",
    "p.m.": "monthly",
}

_MORPHOLOGICAL_SYNONYMS: dict[str, str] = {
    "eligibility": "eligible",
    "students": "student",
    "candidates": "candidate",
    "scholarships": "scholarship",
    "schemes": "scheme",
    "conditions": "condition",
    "requirements": "requirement",
    "applications": "application",
    "qualifications": "qualification",
    "examinations": "examination",
    "exams": "examination",
    "exam": "examination",
    "streams": "stream",
    "boards": "board",
    "marks": "mark",
    "courses": "course",
    "criteria": "criterion",
    "instalment": "installment",
    "instalments": "installment",
    "installments": "installment",
}

# Scope & cohort qualifier terms: specific educational, financial, or demographic categories
_SCOPE_QUALIFIER_TERMS: set[str] = {
    # Educational qualifications & study modes
    "diploma", "polytechnic", "distance", "distance_education", "correspondence",
    "private", "dropout", "lateral", "vocational", "open", "part_time", "part-time",
    "backlog", "reappear", "compartment", "postgraduate", "undergraduate",
    # Financial / economic conditions
    "income", "parental", "family", "salary", "tax", "taxpayer", "land", "acre",
    "hectare", "pension", "wealth", "creamy", "creamy_layer",
    # Employment / status exclusions
    "employed", "salaried", "government", "govt", "employee", "pensioner", "institutional",
    # Other benefit receipt
    "reimbursement", "duplicate", "scholarship",
    # Sharing & transferability
    "shareable", "share",
}


def _tokenize_context(ctx: str) -> set[str]:
    """
    Extract lowercased alphanumeric context keywords with scope and morphological normalization.
    Preserves negation markers (e.g. 'not_eligible') distinct from affirmative 'eligible'.
    """
    if not ctx:
        return set()
    cleaned = ctx.lower()
    # Normalize explicit compound negations so they form single distinct negative tokens
    cleaned = re.sub(r'\b(?:not\s+eligible|non-?eligible|no\s+longer\s+eligible)\b', ' not_eligible ', cleaned)
    cleaned = re.sub(r'\b(?:not\s+allowed|disallowed|not\s+permitted|prohibited)\b', ' not_allowed ', cleaned)
    cleaned = re.sub(r'\b(?:not\s+applicable|inapplicable)\b', ' not_applicable ', cleaned)
    cleaned = re.sub(r'\bineligible\b', ' not_eligible ', cleaned)
    cleaned = re.sub(r'\b(?:distance\s+education|distance\s+mode|distance\s+degrees?)\b', ' distance_education ', cleaned)
    cleaned = re.sub(r'\b(?:correspondence\s+courses?|correspondence\s+mode)\b', ' correspondence ', cleaned)

    words = re.findall(r'[a-zA-Z0-9_]+', cleaned)
    token_set: set[str] = set()
    for w in words:
        if w not in _STOPWORDS:
            # Map frequency and morphological variants
            w_norm = _FREQUENCY_SYNONYMS.get(w, w)
            w_norm = _MORPHOLOGICAL_SYNONYMS.get(w_norm, w_norm)
            token_set.add(w_norm)
    return token_set


def _extract_scope_qualifiers(text: str) -> set[str]:
    """Extract domain, cohort, or qualification restriction terms from text context."""
    tokens = _tokenize_context(text)
    return {t for t in tokens if t in _SCOPE_QUALIFIER_TERMS}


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
        enable_period_aware_numerical_consistency: bool = False,
    ) -> None:
        self.extractor = extractor or FactExtractor(context_window=60)
        self.normalizer = normalizer or FactNormalizer()
        self.enable_period_aware_numerical_consistency = enable_period_aware_numerical_consistency

    @staticmethod
    def _detect_monetary_period(text: str) -> str | None:
        low = (text or "").lower()
        if any(p in low for p in ("per instalment", "per installment", "instalment of", "installment of", "each instalment", "each installment", "instalments of", "installments of")):
            return "installment"
        if any(p in low for p in ("per year", "per annum", "annually", "annual", "p.a.", "yearly", "/year", "a year")):
            return "annually"
        if any(p in low for p in ("per month", "monthly", "p.m.", "/month", "a month")):
            return "monthly"
        if any(p in low for p in ("per quarter", "quarterly", "/quarter", "a quarter")):
            return "quarterly"
        return None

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

        for cf in claim_facts:
            cf.metadata["full_text"] = claim_text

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

            # If candidates found, score them by context similarity and polarity/scope alignment
            scored_candidates: list[tuple[float, Fact]] = []
            for e_cand in candidate_matches:
                sim = _context_similarity(c_fact.context_text, e_cand.context_text)

                if c_fact.fact_type == FactType.POLARITY:
                    c_quals = _extract_scope_qualifiers(c_fact.context_text)
                    e_quals = _extract_scope_qualifiers(e_cand.context_text)

                    # Condition-specific predicate alignment:
                    # If this is a specific predicate (e.g. distance_mode, duplicate_scholarship, diploma_entry, shareable, reservation_policy),
                    # direct predicate match gives top priority
                    if c_fact.normalized_unit and c_fact.normalized_unit == e_cand.normalized_unit:
                        sim += 1.0
                    else:
                        # Condition-specific exclusion precedence: if evidence explicitly negates a condition
                        # asserted in the claim (e.g. correspondence/distance education, duplicate scholarships, diploma entry),
                        # the specific exclusion candidate MUST take precedence over generic background affirmative statements.
                        if e_cand.polarity is False and c_quals and e_quals and c_quals.intersection(e_quals):
                            sim += 0.8
                        elif c_fact.polarity == e_cand.polarity:
                            sim += 0.3
                        if e_quals and not e_quals.issubset(c_quals) and not c_quals.intersection(e_quals):
                            sim -= 0.3

                elif c_fact.fact_type == FactType.CURRENCY:
                    # Currency value alignment: matching numerical amount and currency unit preferred over conflicting amount
                    if (
                        c_fact.normalized_value is not None
                        and e_cand.normalized_value is not None
                        and abs(c_fact.normalized_value - e_cand.normalized_value) < 1e-4
                        and c_fact.normalized_unit == e_cand.normalized_unit
                    ):
                        sim += 0.3

                scored_candidates.append((sim, e_cand))

            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            best_sim, best_e_fact = scored_candidates[0]

            # Context similarity guard: if candidate facts have virtually zero contextual overlap
            # and numerical values do not match, do not force an irrelevant numerical mismatch.
            if (
                c_fact.fact_type in (FactType.CURRENCY, FactType.QUANTITY, FactType.PERCENTAGE)
                and best_sim < 0.08
                and c_fact.normalized_value is not None
                and best_e_fact.normalized_value is not None
                and not math.isclose(float(c_fact.normalized_value), float(best_e_fact.normalized_value), rel_tol=1e-4)
            ):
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
                            f"but available evidence numbers appear in unrelated contextual scopes (similarity={best_sim:.2f})."
                        ),
                        metadata={"claim_fact_id": c_fact.fact_id},
                    )
                )
                continue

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

            elif claim_fact.fact_type == FactType.CURRENCY:
                c_ctx = (claim_fact.context_text or "").lower()
                e_ctx = (e_fact.context_text or "").lower()

                # 1. Disallow pairing central scheme claim amounts with explicit state top-up evidence amounts
                state_markers = ("state government", "state top-up", "state top up", "state share", "state contribution", "state bonus", "state addition", "rythu", "kalia")
                is_c_state = any(m in c_ctx for m in state_markers)
                is_e_state = any(m in e_ctx for m in state_markers)
                if is_e_state and not is_c_state:
                    continue

                # 2. Scope distinction: macro scheme budget vs. per-beneficiary assistance
                macro_budget_markers = ("crore", "budget", "outlay", "earmarked", "total allocation", "total expenditure", "total outlay", "corpus", "budgetary outlay")
                beneficiary_markers = ("per connection", "per beneficiary", "per farmer", "per family", "per student", "per household", "per annum", "per year", "per month", "per installment", "installment of", "financial assistance", "cash assistance", "scholarship of")
                is_c_macro = any(m in c_ctx for m in macro_budget_markers) or "crore" in (claim_fact.original_text or "").lower() or (claim_fact.normalized_value or 0) >= 1e7
                is_e_macro = any(m in e_ctx for m in macro_budget_markers) or "crore" in (e_fact.original_text or "").lower() or (e_fact.normalized_value or 0) >= 1e7
                is_c_beneficiary = any(m in c_ctx for m in beneficiary_markers)
                is_e_beneficiary = any(m in e_ctx for m in beneficiary_markers)
                if (is_e_macro and not is_c_macro and is_c_beneficiary) or (is_c_macro and not is_e_macro and is_e_beneficiary):
                    continue

                # 3. Component vs aggregate package: do not pair an itemized sub-clause breakdown
                # (e.g. cylinder security deposit Rs. 1,250, pressure regulator Rs. 150) against the total assistance package
                subcomponent_markers = ("security deposit", "cylinder deposit", "deposit of cylinder", "pressure regulator", "lpg hose", "domestic gas consumer card", "dgcc", "installation charges", "demonstration charges", "admin charges", "inspection charges", "inspection/ installation")
                package_markers = ("financial assistance", "cash assistance", "total assistance", "assistance package", "connection assistance", "per connection", "assistance of")
                is_c_sub = any(m in c_ctx for m in subcomponent_markers)
                is_e_sub = any(m in e_ctx for m in subcomponent_markers)
                is_c_pkg = any(m in c_ctx for m in package_markers)
                if is_c_pkg and is_e_sub and not is_c_sub:
                    continue

                # 4. Target variant / cylinder size scope (14.2 kg vs 5 kg)
                is_c_14 = "14.2" in c_ctx or "14.2kg" in c_ctx
                is_e_5 = "5 kg" in e_ctx or "5kg" in e_ctx
                if is_c_14 and is_e_5 and ("14.2" not in e_ctx and "14.2kg" not in e_ctx):
                    continue

                # 5. Period-aware monetary alignment (C4-Revised opt-in)
                if self.enable_period_aware_numerical_consistency:
                    c_period = self._detect_monetary_period(c_ctx)
                    e_period = self._detect_monetary_period(e_ctx)
                    if c_period and e_period and c_period != e_period:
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

        # 2b. Percentile
        elif c.fact_type == FactType.PERCENTILE:
            return self._compare_percentile(c, e)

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

        if self.enable_period_aware_numerical_consistency:
            c_ctx_low = (c.context_text or "").lower()
            e_ctx_low = (e.context_text or "").lower()
            c_guaranteed = any(k in c_ctx_low for k in ("guaranteed", "fixed", "every", "all"))
            e_upper = any(k in e_ctx_low for k in ("up to", "upto", "maximum", "at most"))
            if c_guaranteed and e_upper:
                return (
                    ComparisonStatus.MISMATCH,
                    f"Boundary conflict: claim asserts fixed/guaranteed {c.original_text}, whereas evidence specifies an upper limit ({e.original_text}).",
                )
            if any(k in c_ctx_low for k in ("approximately", "about", "around", "roughly", "nearly")) or any(
                k in e_ctx_low for k in ("approximately", "about", "around", "roughly", "nearly")
            ):
                if math.isclose(float(cv), float(ev), rel_tol=0.05):
                    return (
                        ComparisonStatus.MATCH,
                        f"Monetary amounts approximately match: {c.original_text} aligns with {e.original_text} ({cv:,.2f} INR).",
                    )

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

    def _compare_percentile(self, c: Fact, e: Fact) -> tuple[ComparisonStatus, str]:
        cv, ev = c.normalized_value, e.normalized_value
        if cv is None or ev is None:
            return ComparisonStatus.AMBIGUOUS, "Cannot normalize percentile values for comparison."

        # 1. Reference population / stream conflict check
        c_stream = c.metadata.get("stream")
        e_stream = e.metadata.get("stream")
        if c_stream and e_stream and c_stream.lower() != e_stream.lower():
            return (
                ComparisonStatus.MISMATCH,
                f"Reference population conflict: claim specifies '{c_stream}' stream, "
                f"but evidence specifies '{e_stream}' stream.",
            )

        c_exam = c.metadata.get("examination")
        e_exam = e.metadata.get("examination")
        if c_exam and e_exam and c_exam.lower() != e_exam.lower():
            return (
                ComparisonStatus.MISMATCH,
                f"Reference examination conflict: claim specifies '{c_exam}', "
                f"but evidence specifies '{e_exam}'.",
            )

        c_dir = str(c.metadata.get("normalized_direction", "ABOVE")).upper()
        e_dir = str(e.metadata.get("normalized_direction", "ABOVE")).upper()
        c_tail = "UPPER" if c_dir in ("UPPER", "ABOVE", "TOP") else ("LOWER" if c_dir in ("LOWER", "BELOW", "BOTTOM") else ("APPROXIMATE" if c_dir == "APPROXIMATE" else "EXACT"))
        e_tail = "UPPER" if e_dir in ("UPPER", "ABOVE", "TOP") else ("LOWER" if e_dir in ("LOWER", "BELOW", "BOTTOM") else ("APPROXIMATE" if e_dir == "APPROXIMATE" else "EXACT"))

        # 2. Direction / tail mismatch (e.g. upper tail vs lower tail)
        if c_tail != e_tail and c_tail not in ("EXACT", "APPROXIMATE") and e_tail not in ("EXACT", "APPROXIMATE"):
            return (
                ComparisonStatus.MISMATCH,
                f"Percentile direction conflict: claim specifies {c.original_text} "
                f"(tail={c_tail}), but evidence specifies {e.original_text} (tail={e_tail}).",
            )

        # 3. Compare cutoff threshold
        if not math.isclose(float(cv), float(ev), abs_tol=0.1):
            return (
                ComparisonStatus.MISMATCH,
                f"Percentiles conflict: claim specifies {c.original_text} (cutoff {cv:g}th percentile), "
                f"but evidence specifies {e.original_text} (cutoff {ev:g}th percentile).",
            )

        # 4. Equal cutoff threshold: evaluate boundary operators
        c_op = str(c.metadata.get("normalized_boundary_operator", c.metadata.get("boundary_operator", "EXACTLY"))).upper()
        e_op = str(e.metadata.get("normalized_boundary_operator", e.metadata.get("boundary_operator", "EXACTLY"))).upper()

        # 4a. Identical boundary operators
        if c_op == e_op:
            if c_op == "APPROXIMATELY":
                return (
                    ComparisonStatus.MATCH,
                    f"Approximate percentiles match: both claim and evidence specify approximate relation near {cv:g}th percentile "
                    f"('{c.original_text}' vs '{e.original_text}').",
                )
            op_sym = {"ABOVE": ">", "AT_LEAST": ">=", "BELOW": "<", "AT_MOST": "<=", "EXACTLY": "=", "TOP_COHORT": "Top cohort", "BOTTOM_COHORT": "Bottom cohort"}.get(c_op, "")
            sym_str = f" ({op_sym} {cv:g})" if op_sym else ""
            return (
                ComparisonStatus.MATCH,
                f"Percentiles match: both claim and evidence specify {c_op}{sym_str} with cutoff {cv:g}th percentile "
                f"('{c.original_text}' vs '{e.original_text}').",
            )

        # 4b. Approximate relation vs non-approximation
        if c_op == "APPROXIMATELY" or e_op == "APPROXIMATELY":
            return (
                ComparisonStatus.AMBIGUOUS,
                f"Approximate percentile relation: claim specifies {c.original_text} and evidence specifies {e.original_text}. "
                f"An approximate specification cannot be equated to an exact or strict boundary.",
            )

        # 4c. Top cohort vs Above (> cutoff)
        if (c_op == "TOP_COHORT" and e_op == "ABOVE") or (c_op == "ABOVE" and e_op == "TOP_COHORT"):
            raw_pct = c.metadata.get("raw_value") if c_op == "TOP_COHORT" else e.metadata.get("raw_value")
            cohort_val = raw_pct if raw_pct is not None else round(100.0 - float(cv), 1)
            return (
                ComparisonStatus.MATCH,
                f"Semantically equivalent percentiles match: claim specifies {c.original_text} and evidence specifies {e.original_text} "
                f"(Top {cohort_val:g}% cohort corresponds to > {cv:g}th percentile cutoff; administratively equivalent in scheme qualifying guidelines).",
            )

        # 4d. Top cohort vs At Least (>= cutoff) - Boundary tie ambiguity
        if (c_op == "TOP_COHORT" and e_op == "AT_LEAST") or (c_op == "AT_LEAST" and e_op == "TOP_COHORT"):
            raw_pct = c.metadata.get("raw_value") if c_op == "TOP_COHORT" else e.metadata.get("raw_value")
            cohort_val = raw_pct if raw_pct is not None else round(100.0 - float(cv), 1)
            return (
                ComparisonStatus.AMBIGUOUS,
                f"Cohort boundary ambiguity: '{c.original_text}' specifies a quantile cohort (Top {cohort_val:g}%), "
                f"whereas '{e.original_text}' specifies an inclusive boundary (>= {cv:g}th percentile). "
                f"In discrete distributions with score ties, candidates at the exact {cv:g}th percentile cutoff may cause the qualifying group to differ from the top {cohort_val:g}% cohort.",
            )

        # 4e. Bottom cohort vs Below (< cutoff)
        if (c_op == "BOTTOM_COHORT" and e_op == "BELOW") or (c_op == "BELOW" and e_op == "BOTTOM_COHORT"):
            raw_pct = c.metadata.get("raw_value") if c_op == "BOTTOM_COHORT" else e.metadata.get("raw_value")
            cohort_val = raw_pct if raw_pct is not None else float(cv)
            return (
                ComparisonStatus.MATCH,
                f"Semantically equivalent percentiles match: claim specifies {c.original_text} and evidence specifies {e.original_text} "
                f"(Bottom {cohort_val:g}% cohort corresponds to < {cv:g}th percentile cutoff).",
            )

        # 4f. Bottom cohort vs At Most (<= cutoff)
        if (c_op == "BOTTOM_COHORT" and e_op == "AT_MOST") or (c_op == "AT_MOST" and e_op == "BOTTOM_COHORT"):
            raw_pct = c.metadata.get("raw_value") if c_op == "BOTTOM_COHORT" else e.metadata.get("raw_value")
            cohort_val = raw_pct if raw_pct is not None else float(cv)
            return (
                ComparisonStatus.AMBIGUOUS,
                f"Cohort boundary ambiguity: '{c.original_text}' specifies a quantile cohort (Bottom {cohort_val:g}%), "
                f"whereas '{e.original_text}' specifies an inclusive boundary (<= {cv:g}th percentile).",
            )

        # 4g. Strict vs inclusive boundary operator mismatch
        if (c_op in ("ABOVE", "AT_LEAST") and e_op in ("ABOVE", "AT_LEAST")) or (c_op in ("BELOW", "AT_MOST") and e_op in ("BELOW", "AT_MOST")):
            strict_op = "ABOVE" if "ABOVE" in (c_op, e_op) else "BELOW"
            incl_op = "AT_LEAST" if "AT_LEAST" in (c_op, e_op) else "AT_MOST"
            strict_sym = ">" if strict_op == "ABOVE" else "<"
            incl_sym = ">=" if incl_op == "AT_LEAST" else "<="
            return (
                ComparisonStatus.MISMATCH,
                f"Boundary operator conflict: claim specifies {c_op} ('{c.original_text}'), "
                f"but evidence specifies {e_op} ('{e.original_text}'). "
                f"At cutoff {cv:g}th percentile, strict ({strict_sym} {cv:g}) versus inclusive ({incl_sym} {cv:g}) boundary conditions differ.",
            )

        # 4h. All other operator conflicts (e.g. EXACTLY vs ABOVE, EXACTLY vs AT_LEAST)
        return (
            ComparisonStatus.MISMATCH,
            f"Boundary operator conflict: claim specifies {c_op} ('{c.original_text}'), "
            f"but evidence specifies {e_op} ('{e.original_text}').",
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

        # Scope & population qualification check:
        # A negative exclusion is orthogonal if its subject population / qualification scope
        # is NOT asserted in the claim.
        c_scope_text = c.metadata.get("full_text") or c.context_text
        c_quals = _extract_scope_qualifiers(c_scope_text)
        e_quals = _extract_scope_qualifiers(e.context_text)

        # Condition-specific exclusion check: if claim asserts an affirmative entitlement and evidence
        # explicitly refutes or excludes that exact condition/cohort:
        if c.normalized_unit in ("distance_mode", "duplicate_scholarship", "diploma_entry", "shareable"):
            return (
                ComparisonStatus.MISMATCH,
                f"Condition-specific exclusion rule triggered for '{pred}': claim asserts '{c.original_text}' (polarity={cp}), "
                f"but evidence explicitly refutes/disqualifies via '{e.original_text}' (polarity={ep}).",
            )

        # If evidence negation is qualified by specific cohort / exclusion terms that are absent from the claim,
        # it is an orthogonal condition and not a direct contradiction of the general claim assertion.
        if ep is False and e_quals and not e_quals.issubset(c_quals) and not c_quals.intersection(e_quals):
            unmatched = e_quals - c_quals
            return (
                ComparisonStatus.AMBIGUOUS,
                f"Evidence negation '{e.original_text}' applies to specific cohort/condition "
                f"({', '.join(sorted(unmatched))}) not asserted in the claim; cannot determine direct polarity conflict.",
            )

        # If claim is negative but evidence is affirmative and qualified by terms absent from the claim
        if cp is False and e_quals and not e_quals.issubset(c_quals) and not c_quals.intersection(e_quals):
            unmatched = e_quals - c_quals
            return (
                ComparisonStatus.AMBIGUOUS,
                f"Evidence affirmative '{e.original_text}' applies to specific cohort/condition "
                f"({', '.join(sorted(unmatched))}) not asserted in the claim; cannot determine direct polarity conflict.",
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


def get_consistency_checker(
    reset: bool = False,
    enable_period_aware_numerical_consistency: bool | None = None,
) -> ConsistencyChecker:
    """Return the singleton ConsistencyChecker instance."""
    global _DEFAULT_CHECKER
    if enable_period_aware_numerical_consistency is not None:
        return ConsistencyChecker(
            enable_period_aware_numerical_consistency=enable_period_aware_numerical_consistency
        )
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
