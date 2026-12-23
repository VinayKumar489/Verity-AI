"""
verity/verification/final_decision.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
D8 – Evidence-Aware Final Decision Engine.

Consumes the structured outputs of upstream stages (C4 matching, C5 ranking,
D1 NLI inference, D2 numerical consistency, D3 temporal validation, D4 contradiction
analysis, D5 source reliability, D6 provenance validation, and D7 signal aggregation)
and produces a defensible, claim-level assessment with evidence-linked explanations
and transparent uncertainty indicators.

Core Design Principles
-----------------------
- **Evidence Eligibility (D8.1)**: Pre-filters and weights evidence by semantic relevance,
  temporal applicability (evaluated against reference date), document integrity (SHA-256),
  and source authority.
- **Claim-Level Categorization (D8.2)**: Assigns one of six mutually exclusive, canonical
  categories:
    * SUPPORTED
    * CONTRADICTED
    * PARTIALLY_SUPPORTED
    * INSUFFICIENT_EVIDENCE
    * CONFLICTING_EVIDENCE
    * TEMPORALLY_UNDETERMINED
- **Confidence & Uncertainty (D8.3)**: Computes an interpretable `decision_strength` in [0.0, 1.0]
  reflecting evidential consensus, multi-source corroboration, and signal alignment.
  Explicitly distinguished from a calibrated Bayesian probability of factual truth.
- **Evidence-Linked Explanations (D8.4)**: Generates structured, citation-traceable rationales
  referencing source documents, passage identifiers, page numbers, exact quotes, and temporal bounds.
- **Overall Answer Aggregation**: Synthesizes claim assessments into an overall answer-level
  assessment while preserving individual claim nuances without forcing a naive binary verdict.

Public API
----------
  DecisionCategory            – Enum of canonical verification outcomes.
  DecisionReason              – Enum of specific causal decision rationale tags.
  EligibleEvidence            – Dataclass representing an evaluated, filtered evidence passage.
  ClaimDecision               – Dataclass for claim-level verification decision and explanation.
  OverallAnswerDecision       – Dataclass for aggregated answer-level verification outcome.
  FinalDecisionResult         – Dataclass bundling claim decisions and overall answer decision.
  DecisionConfig              – Configuration parameters for decision thresholds.
  EvidenceAwareDecisionEngine – Engine executing the D8.1–D8.4 decision pipeline.
  get_decision_engine         – Singleton factory for EvidenceAwareDecisionEngine.
  make_final_decision         – Standalone function to evaluate a claim and signal bundle.
  DecisionEngineError         – Base exception for final decision engine failures.
  InvalidDecisionInputError   – Raised on malformed, null, or invalid decision inputs.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

from verity.claims.matcher import ClaimEvidenceMatch, MatchRelationship
from verity.retrieval.ranker import RankedEvidence, RankedEvidenceSet
from verity.verification.consistency import ComparisonStatus, ConsistencyResult
from verity.verification.contradiction import (
    ConflictSeverity,
    ConflictType,
    ContradictionAnalysisResult,
    EvidenceConflict,
)
from verity.verification.nli import NLILabel, NLIResult
from verity.verification.provenance import (
    DocumentIntegrityStatus,
    FreshnessStatus,
    ProvenanceValidationResult,
    SourceIdentityStatus,
)
from verity.verification.signal_aggregator import (
    ClaimEvidenceSynthesis,
    VerificationSignalBundle,
)
from verity.verification.source_reliability import (
    AuthorityTier,
    ReliabilityLabel,
    SourceReliabilityResult,
)
from verity.verification.temporal import TemporalStatus, TemporalValidationResult

if TYPE_CHECKING:
    from verity.claims.extractor import ExtractedClaim
    from verity.schemas import Claim

logger = logging.getLogger(__name__)


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class DecisionEngineError(Exception):
    """Base exception for all D8 final decision engine failures."""


class InvalidDecisionInputError(DecisionEngineError):
    """Raised when an input to the decision engine is missing, null, or malformed."""


# ── Enumerations ──────────────────────────────────────────────────────────────

class DecisionCategory(str, Enum):
    """
    Canonical claim-level verification outcome categories.
    """

    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    TEMPORALLY_UNDETERMINED = "TEMPORALLY_UNDETERMINED"


class DecisionReason(str, Enum):
    """
    Specific causal reasons justifying the assigned decision category.
    """

    # Supported reasons
    CORROBORATED_BY_OFFICIAL_SOURCE = "corroborated_by_official_source"
    MULTI_SOURCE_CORROBORATION = "multi_source_corroboration"
    NUMERICAL_AND_RULE_CONSISTENT = "numerical_and_rule_consistent"
    TEMPORALLY_CURRENT = "temporally_current"

    # Contradicted reasons
    DIRECT_NLI_CONTRADICTION = "direct_nli_contradiction"
    NUMERICAL_OR_FACTUAL_MISMATCH = "numerical_or_factual_mismatch"
    EVIDENCE_GROUNDED_NUMERIC_PRECEDENCE = "evidence_grounded_numeric_precedence"
    IRRELEVANT_NLI_ENTAILMENT_DISCOUNTED = "irrelevant_nli_entailment_discounted"
    CRITICAL_ATTRIBUTE_CONTRADICTION = "critical_attribute_contradiction"
    OFFICIAL_EXCLUSION_RULE_TRIGGERED = "official_exclusion_rule_triggered"

    # Partially supported reasons
    PARTIAL_PREDICATE_MATCH = "partial_predicate_match"
    QUALIFIER_MISMATCH = "qualifier_mismatch"
    CORE_FACT_VERIFIED_QUALIFIERS_UNSUPPORTED = "core_fact_verified_qualifiers_unsupported"

    # Insufficient evidence reasons
    NO_RELEVANT_EVIDENCE = "no_relevant_evidence"
    BELOW_RELEVANCE_THRESHOLD = "below_relevance_threshold"
    ALL_EVIDENCE_INELIGIBLE = "all_evidence_ineligible"
    MISSING_PRIMARY_SOURCE = "missing_primary_source"

    # Conflicting evidence reasons
    SOURCE_CONFLICT_UNRESOLVED = "source_conflict_unresolved"
    HIGH_SEVERITY_CONTRADICTION = "high_severity_contradiction"
    INTER_MINISTERIAL_DISCREPANCY = "inter_ministerial_discrepancy"

    # Temporal undetermined reasons
    TEMPORAL_SUPERSEDED_EVIDENCE = "temporal_superseded_evidence"
    TEMPORAL_FUTURE_POLICY_PERIOD = "temporal_future_policy_period"
    TEMPORAL_NOT_YET_EFFECTIVE = "temporal_not_yet_effective"
    TEMPORAL_HISTORICAL_ONLY = "temporal_historical_only"

    # Integrity & authority notes
    PROVENANCE_INTEGRITY_COMPROMISED = "provenance_integrity_compromised"
    LOW_AUTHORITY_SOURCE = "low_authority_source"


# ── Structured Models ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EligibleEvidence:
    """
    Evaluated evidence passage with filtered eligibility status and provenance context.
    """

    evidence_id: str
    chunk_id: str
    source_id: str
    doc_title: Optional[str]
    authority_tier: int
    reliability_score: float
    relationship: str
    similarity_score: float
    ranking_score: float
    temporal_status: str
    integrity_status: str
    evidence_text: str
    start_page: Optional[int] = None
    end_page: Optional[int] = None
    source_url: Optional[str] = None
    published_date: Optional[str] = None
    effective_date: Optional[str] = None
    version_label: Optional[str] = None
    is_external: bool = False
    content_hash: Optional[str] = None
    is_eligible: bool = True
    ineligibility_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClaimDecision:
    """
    Defensible, claim-level assessment with evidence-linked explanation.
    """

    claim_id: str
    claim_text: str
    category: DecisionCategory
    decision_strength: float  # [0.0, 1.0] - Heuristic consensus, not truth probability
    reasons: tuple[DecisionReason, ...]
    supporting_evidence_ids: tuple[str, ...] = ()
    contradicting_evidence_ids: tuple[str, ...] = ()
    key_quotes: tuple[str, ...] = ()
    temporal_considerations: tuple[str, ...] = ()
    source_reliability_notes: tuple[str, ...] = ()
    unresolved_conflicts: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert decision to a JSON-serializable dictionary."""
        return {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "category": self.category.value,
            "decision_strength": round(self.decision_strength, 4),
            "reasons": [r.value for r in self.reasons],
            "supporting_evidence_ids": list(self.supporting_evidence_ids),
            "contradicting_evidence_ids": list(self.contradicting_evidence_ids),
            "key_quotes": list(self.key_quotes),
            "temporal_considerations": list(self.temporal_considerations),
            "source_reliability_notes": list(self.source_reliability_notes),
            "unresolved_conflicts": list(self.unresolved_conflicts),
            "limitations": list(self.limitations),
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class OverallAnswerDecision:
    """
    Aggregated answer-level assessment across all constituent claims.
    """

    category: DecisionCategory
    claims_breakdown: dict[str, int]
    total_claims: int
    decision_strength: float
    summary: str
    unresolved_conflicts_count: int = 0
    limitations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Convert overall decision to a JSON-serializable dictionary."""
        return {
            "category": self.category.value,
            "claims_breakdown": dict(self.claims_breakdown),
            "total_claims": self.total_claims,
            "decision_strength": round(self.decision_strength, 4),
            "summary": self.summary,
            "unresolved_conflicts_count": self.unresolved_conflicts_count,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class FinalDecisionResult:
    """
    Complete output container from D8 decision engine.
    """

    claim_decisions: dict[str, ClaimDecision]
    overall_decision: OverallAnswerDecision


@dataclass(frozen=True)
class DecisionConfig:
    """
    Configuration parameters and thresholds for the D8 decision engine.
    """

    min_similarity_threshold: float = 0.40
    min_entailment_threshold: float = 0.50
    min_contradiction_threshold: float = 0.50
    min_reliability_score: float = 0.30
    allow_future_evidence: bool = False
    allow_superseded_evidence: bool = False
    high_severity_conflict_blocks_support: bool = True
    max_key_quotes_per_claim: int = 3
    max_quote_length: int = 280
    enable_exclusion_precedence: bool = True
    enable_evidence_grounded_contradiction_gating: bool = False
    enable_calibrated_multiclause_aggregation: bool = False
    enable_evidence_grounded_numeric_precedence: bool = False
    enable_critical_claim_aggregation: bool = False
    grounded_contradiction_min_score: float = 0.75
    exclude_not_relevant_from_decisive_sets: bool = False
    require_relevant_match_for_numeric_support: bool = False
    use_authority_aware_corroboration: bool = False
    require_confirmed_temporal_for_current_reason: bool = False


# ── Decision Engine ───────────────────────────────────────────────────────────

class EvidenceAwareDecisionEngine:
    """
    D8 – Evidence-Aware Final Decision Engine.

    Executes a 4-stage pipeline:
    1. D8.1 Evidence Eligibility Evaluator
    2. D8.2 Claim-Level Decision Categorizer
    3. D8.3 Confidence and Uncertainty Assessor
    4. D8.4 Structured Explanation Generator
    """

    def __init__(self, config: Optional[DecisionConfig] = None) -> None:
        if config is not None:
            self.config = config
        else:
            try:
                from verity.config import get_settings
                cfg = get_settings().decision
                self.config = DecisionConfig(
                    min_similarity_threshold=cfg.min_similarity_threshold,
                    min_entailment_threshold=cfg.min_entailment_threshold,
                    min_contradiction_threshold=cfg.min_contradiction_threshold,
                    min_reliability_score=cfg.min_reliability_score,
                    allow_future_evidence=cfg.allow_future_evidence,
                    allow_superseded_evidence=cfg.allow_superseded_evidence,
                    high_severity_conflict_blocks_support=cfg.high_severity_conflict_blocks_support,
                    enable_exclusion_precedence=getattr(cfg, "enable_exclusion_precedence", True),
                    enable_evidence_grounded_contradiction_gating=getattr(cfg, "enable_evidence_grounded_contradiction_gating", False),
                    enable_calibrated_multiclause_aggregation=getattr(cfg, "enable_calibrated_multiclause_aggregation", False),
                    enable_evidence_grounded_numeric_precedence=getattr(cfg, "enable_evidence_grounded_numeric_precedence", False),
                    enable_critical_claim_aggregation=getattr(cfg, "enable_critical_claim_aggregation", False),
                    grounded_contradiction_min_score=getattr(cfg, "grounded_contradiction_min_score", 0.75),
                )
            except Exception:
                self.config = DecisionConfig()

    # ── D8.1: Evidence Eligibility Evaluator ───────────────────────────────────

    def evaluate_evidence_eligibility(
        self,
        ranked_evidence: Sequence[RankedEvidence | ClaimEvidenceMatch],
        temporal_results: Optional[Sequence[TemporalValidationResult]] = None,
        source_reliability: Optional[Sequence[SourceReliabilityResult]] = None,
        provenance_results: Optional[Sequence[ProvenanceValidationResult]] = None,
        reference_date: Optional[str] = None,
    ) -> list[EligibleEvidence]:
        """
        Filter, evaluate, and weight evidence passages based on multi-dimensional criteria.

        Criteria:
        - Relevance: similarity / ranking score must meet minimum threshold.
        - Temporal: passage must be effective at reference date (not superseded, not future).
        - Provenance: document integrity (SHA-256) must not be corrupted.
        - Authority: source reliability score must meet minimum baseline.
        """
        temp_map: dict[str, TemporalValidationResult] = {}
        if temporal_results:
            for t in temporal_results:
                if t.evidence_id:
                    temp_map[t.evidence_id] = t

        rel_map: dict[str, SourceReliabilityResult] = {}
        if source_reliability:
            for sr in source_reliability:
                if sr.source_id:
                    rel_map[sr.source_id] = sr

        prov_map: dict[str, ProvenanceValidationResult] = {}
        if provenance_results:
            for p in provenance_results:
                if p.evidence_id:
                    prov_map[p.evidence_id] = p

        evaluated: list[EligibleEvidence] = []

        for item in ranked_evidence:
            ev_id = getattr(item, "evidence_id", "") or "ev-unknown"
            chunk_id = getattr(item, "chunk_id", "") or ""
            source_id = getattr(item, "source_id", "") or ""
            doc_title = getattr(item, "doc_title", None) or getattr(item, "source_file", None)
            ev_text = getattr(item, "evidence_text", "") or ""
            start_page = getattr(item, "start_page", None)
            end_page = getattr(item, "end_page", None)
            src_url = getattr(item, "source_url", None)
            pub_date = getattr(item, "published_date", None)
            eff_date = getattr(item, "effective_date", None)
            v_label = getattr(item, "version_label", None)
            metadata = getattr(item, "metadata", {}) or {}
            is_ext = bool(metadata.get("is_external", False))

            # Similarity & ranking
            sim_score = float(getattr(item, "similarity_score", 0.0) or 0.0)
            rank_score = float(getattr(item, "ranking_score", sim_score) or sim_score)

            # Relationship
            rel_val = getattr(item, "relationship", MatchRelationship.NOT_RELEVANT)
            rel_str = rel_val.value if hasattr(rel_val, "value") else str(rel_val)

            # Temporal status
            temp_res = temp_map.get(ev_id)
            if temp_res is not None:
                temp_st = temp_res.temporal_status.value if hasattr(temp_res.temporal_status, "value") else str(temp_res.temporal_status)
            else:
                temp_st = TemporalStatus.VALID_AT_REFERENCE_DATE.value

            # Provenance integrity status
            prov_res = prov_map.get(ev_id)
            if prov_res is not None:
                doc_integ = (
                    prov_res.document_integrity_status.value
                    if hasattr(prov_res.document_integrity_status, "value")
                    else str(prov_res.document_integrity_status)
                )
            else:
                doc_integ = DocumentIntegrityStatus.MATCH.value

            # Source authority & reliability
            sr_res = rel_map.get(source_id)
            if sr_res is not None:
                tier_val = getattr(sr_res, "authority_tier", 1)
                tier_int = tier_val.value if hasattr(tier_val, "value") else int(tier_val)
                rel_score = float(
                    getattr(sr_res, "overall_reliability_score", None)
                    or getattr(sr_res, "composite_score", 0.8)
                )
            else:
                tier_int = int(getattr(item, "authority_tier", 1) or 1)
                rel_score = 0.85 if tier_int == 1 else 0.70

            # ── Check Eligibility ─────────────────────────────────────────────
            is_eligible = True
            ineligibility_reasons: list[str] = []

            # 1. Temporal applicability
            if temp_st == TemporalStatus.NOT_YET_EFFECTIVE.value and not self.config.allow_future_evidence:
                is_eligible = False
                ineligibility_reasons.append(
                    f"Evidence is not yet effective at evaluation reference date ({reference_date or 'unspecified'})."
                )
            elif temp_st == TemporalStatus.SUPERSEDED.value and not self.config.allow_superseded_evidence:
                is_eligible = False
                ineligibility_reasons.append(
                    f"Evidence has been superseded by an updated policy version prior to reference date ({reference_date or 'unspecified'})."
                )

            # 2. Provenance integrity
            if doc_integ in (DocumentIntegrityStatus.MISMATCH.value, "corrupted", "mismatch"):
                is_eligible = False
                ineligibility_reasons.append("Evidence document integrity check failed (SHA-256 fingerprint mismatch).")

            # 3. Source reliability
            if rel_score < self.config.min_reliability_score:
                is_eligible = False
                ineligibility_reasons.append(
                    f"Source reliability score ({rel_score:.2f}) is below minimum threshold ({self.config.min_reliability_score:.2f})."
                )

            # 4. Semantic relevance
            if sim_score < self.config.min_similarity_threshold and rank_score < self.config.min_similarity_threshold:
                is_eligible = False
                ineligibility_reasons.append(
                    f"Similarity score ({sim_score:.2f}) is below minimum relevance threshold ({self.config.min_similarity_threshold:.2f})."
                )

            evaluated.append(
                EligibleEvidence(
                    evidence_id=ev_id,
                    chunk_id=chunk_id,
                    source_id=source_id,
                    doc_title=doc_title,
                    authority_tier=tier_int,
                    reliability_score=rel_score,
                    relationship=rel_str,
                    similarity_score=sim_score,
                    ranking_score=rank_score,
                    temporal_status=temp_st,
                    integrity_status=doc_integ,
                    evidence_text=ev_text,
                    start_page=start_page,
                    end_page=end_page,
                    source_url=src_url,
                    published_date=pub_date,
                    effective_date=eff_date,
                    version_label=v_label,
                    is_external=is_ext,
                    content_hash=metadata.get("document_content_hash") or metadata.get("content_sha256"),
                    is_eligible=is_eligible,
                    ineligibility_reasons=tuple(ineligibility_reasons),
                )
            )

        return evaluated

    # ── D8.2 & D8.3: Claim Decision & Confidence Assessor ──────────────────────

    def decide_claim(
        self,
        claim_id: str,
        claim_text: str,
        eligible_evidence: Sequence[EligibleEvidence],
        all_evaluated_evidence: Sequence[EligibleEvidence],
        nli_results: Optional[Sequence[NLIResult]] = None,
        consistency_results: Optional[Sequence[ConsistencyResult]] = None,
        temporal_results: Optional[Sequence[TemporalValidationResult]] = None,
        contradiction_result: Optional[ContradictionAnalysisResult] = None,
        synthesis: Optional[ClaimEvidenceSynthesis] = None,
        reference_date: Optional[str] = None,
    ) -> ClaimDecision:
        """
        Evaluate eligible evidence and modular signals to produce a claim-level decision.
        """
        reasons: list[DecisionReason] = []
        supp_ids: list[str] = []
        contra_ids: list[str] = []
        key_quotes: list[str] = []
        temporal_notes: list[str] = []
        reliability_notes: list[str] = []
        unresolved_conflicts: list[str] = []
        limitations: list[str] = []

        nli_by_eid: dict[str, NLIResult] = {n.evidence_id: n for n in (nli_results or []) if n.evidence_id}
        cons_by_eid: dict[str, ConsistencyResult] = {
            getattr(c, "evidence_id", ""): c for c in (consistency_results or []) if getattr(c, "evidence_id", "")
        }
        if not cons_by_eid and consistency_results and len(consistency_results) == 1 and len(eligible_evidence) == 1:
            cons_by_eid[eligible_evidence[0].evidence_id] = consistency_results[0]

        # ── Step A: Check for Empty or All-Ineligible Evidence ──────────────────
        if not all_evaluated_evidence:
            cat = DecisionCategory.INSUFFICIENT_EVIDENCE
            reasons.append(DecisionReason.NO_RELEVANT_EVIDENCE)
            limitations.append("No candidate evidence passages were retrieved for this claim from local or external sources.")
            strength = 0.10
            return self._build_claim_decision(
                claim_id=claim_id,
                claim_text=claim_text,
                category=cat,
                strength=strength,
                reasons=reasons,
                supp_ids=supp_ids,
                contra_ids=contra_ids,
                key_quotes=key_quotes,
                temporal_notes=temporal_notes,
                reliability_notes=reliability_notes,
                unresolved_conflicts=unresolved_conflicts,
                limitations=limitations,
                evidence_context=[],
            )

        if not eligible_evidence:
            # All evidence was filtered out during eligibility
            reasons.append(DecisionReason.ALL_EVIDENCE_INELIGIBLE)

            # Check if all were excluded due to future policy period (Step 7 finding)
            all_future = all(
                ev.temporal_status == TemporalStatus.NOT_YET_EFFECTIVE.value
                for ev in all_evaluated_evidence
            )
            all_superseded = all(
                ev.temporal_status == TemporalStatus.SUPERSEDED.value
                for ev in all_evaluated_evidence
            )

            if all_future:
                cat = DecisionCategory.TEMPORALLY_UNDETERMINED
                reasons.append(DecisionReason.TEMPORAL_FUTURE_POLICY_PERIOD)
                temporal_notes.append(
                    f"All candidate evidence pertains to a future policy period relative to reference date '{reference_date or 'unspecified'}'. "
                    "Evidence cannot confirm or refute current historical policy validity."
                )
                strength = 0.70
            elif all_superseded:
                cat = DecisionCategory.TEMPORALLY_UNDETERMINED
                reasons.append(DecisionReason.TEMPORAL_SUPERSEDED_EVIDENCE)
                temporal_notes.append(
                    f"All candidate evidence was superseded prior to reference date '{reference_date or 'unspecified'}'."
                )
                strength = 0.65
            else:
                cat = DecisionCategory.INSUFFICIENT_EVIDENCE
                reasons.append(DecisionReason.BELOW_RELEVANCE_THRESHOLD)
                limitations.append(
                    "All retrieved passages failed eligibility filtering due to low relevance, temporal mismatch, or integrity failures."
                )
                strength = 0.20

            return self._build_claim_decision(
                claim_id=claim_id,
                claim_text=claim_text,
                category=cat,
                strength=strength,
                reasons=reasons,
                supp_ids=supp_ids,
                contra_ids=contra_ids,
                key_quotes=key_quotes,
                temporal_notes=temporal_notes,
                reliability_notes=reliability_notes,
                unresolved_conflicts=unresolved_conflicts,
                limitations=limitations,
                evidence_context=list(all_evaluated_evidence),
            )

        # ── Step B: Cross-Evidence Contradiction Analysis (D4) ────────────────
        has_unresolved_high_conflict = False
        if contradiction_result is not None:
            for cf in contradiction_result.conflicts:
                distinct_cf_sources = set(s for s in cf.source_ids if s)
                if (
                    cf.severity in (ConflictSeverity.HIGH, ConflictSeverity.HIGH.value)
                    and cf.conflict_type != ConflictType.POLICY_VERSION_CONFLICT
                    and len(cf.evidence_ids) >= 2
                    and len(distinct_cf_sources) >= 2
                ):
                    has_unresolved_high_conflict = True
                    unresolved_conflicts.append(cf.explanation)

        # ── Step C: Analyze Eligible Evidence Signals ─────────────────────────
        supporting_sources: set[str] = set()
        contradicting_sources: set[str] = set()
        partial_evidence_ids: list[str] = []

        has_nli_contradiction = False
        has_numerical_mismatch = False
        has_nli_entailment = False
        has_numerical_match = False
        has_exclusion_rule_triggered = False

        for ev in eligible_evidence:
            nli = nli_by_eid.get(ev.evidence_id)
            cons = cons_by_eid.get(ev.evidence_id)

            ev_has_mismatch = False
            ev_has_match = False
            ev_has_exclusion = False

            ev_is_not_relevant = ev.relationship in (MatchRelationship.NOT_RELEVANT.value, "not_relevant")
            ev_is_relevant_support = ev.relationship in (
                MatchRelationship.SUPPORTS.value,
                "supports",
                MatchRelationship.PARTIALLY_SUPPORTS.value,
                "partially_supports",
            )

            # Consistency analysis
            if cons is not None:
                c_status = getattr(cons, "overall_status", "")
                c_stat_str = c_status.value if hasattr(c_status, "value") else str(c_status)
                if c_stat_str in ("INCONSISTENT", ComparisonStatus.MISMATCH.value, "MISMATCH") or getattr(cons, "mismatched_count", 0) > 0:
                    if self.config.exclude_not_relevant_from_decisive_sets and ev_is_not_relevant:
                        limitations.append(
                            f"Excluded NOT_RELEVANT passage '{ev.evidence_id}' from decisive contradiction set despite D2 numeric mismatch."
                        )
                    else:
                        has_numerical_mismatch = True
                        ev_has_mismatch = True
                        if ev.evidence_id not in contra_ids:
                            contra_ids.append(ev.evidence_id)
                        contradicting_sources.add(ev.source_id or ev.chunk_id)
                elif c_stat_str in ("CONSISTENT", ComparisonStatus.MATCH.value, "MATCH") and getattr(cons, "matched_count", 0) > 0:
                    if self.config.exclude_not_relevant_from_decisive_sets and ev_is_not_relevant:
                        limitations.append(
                            f"Excluded NOT_RELEVANT passage '{ev.evidence_id}' from decisive support set despite bare D2 numeric match."
                        )
                    elif self.config.require_relevant_match_for_numeric_support and not ev_is_relevant_support:
                        limitations.append(
                            f"Require relevant C4 relationship before D2 numeric match on '{ev.evidence_id}' can establish support."
                        )
                    else:
                        has_numerical_match = True
                        ev_has_match = True
                        if ev.evidence_id not in supp_ids:
                            supp_ids.append(ev.evidence_id)
                        supporting_sources.add(ev.source_id or ev.chunk_id)

                # Check for explicit condition-specific exclusion rule trigger
                for comp in getattr(cons, "comparisons", []):
                    expl = getattr(comp, "explanation", "") or ""
                    stat = getattr(comp, "status", None)
                    if (
                        stat == ComparisonStatus.MISMATCH
                        and ("exclusion" in expl.lower() or "disqualif" in expl.lower() or "polarity conflict for" in expl.lower())
                    ):
                        has_exclusion_rule_triggered = True
                        has_numerical_mismatch = True
                        ev_has_exclusion = True
                        ev_has_mismatch = True
                        if ev.evidence_id not in contra_ids:
                            contra_ids.append(ev.evidence_id)
                        contradicting_sources.add(ev.source_id or ev.chunk_id)

            # NLI analysis
            nli_label = getattr(nli, "predicted_label", None)
            if nli_label is not None:
                nli_val = nli_label.value if hasattr(nli_label, "value") else str(nli_label)
                if nli_val == NLILabel.CONTRADICTION.value and nli.contradiction_score >= self.config.min_contradiction_threshold:
                    # OPT-2 Gating: When enabled, require verifiable grounded contradiction
                    is_grounded = True
                    if self.config.enable_evidence_grounded_contradiction_gating:
                        is_grounded = (
                            ev_has_mismatch
                            or ev_has_exclusion
                            or (nli.contradiction_score >= self.config.grounded_contradiction_min_score)
                        )

                    if is_grounded:
                        has_nli_contradiction = True
                        if ev.evidence_id not in contra_ids:
                            contra_ids.append(ev.evidence_id)
                        contradicting_sources.add(ev.source_id or ev.chunk_id)
                    else:
                        # Ungrounded contradiction: if C4 matcher asserted support, do not discard support
                        if ev.relationship in (MatchRelationship.SUPPORTS.value, "supports"):
                            if ev.evidence_id not in supp_ids:
                                supp_ids.append(ev.evidence_id)
                            supporting_sources.add(ev.source_id or ev.chunk_id)
                elif nli_val == NLILabel.ENTAILMENT.value and nli.entailment_score >= self.config.min_entailment_threshold:
                    if self.config.enable_evidence_grounded_numeric_precedence and (
                        ev.relationship in (MatchRelationship.NOT_RELEVANT.value, "not_relevant")
                        or ev_has_mismatch
                    ):
                        limitations.append(
                            f"Discounted NLI entailment on passage '{ev.evidence_id}' (C4 relationship={ev.relationship}, D2_mismatch={ev_has_mismatch})."
                        )
                    else:
                        has_nli_entailment = True
                        if ev.evidence_id not in supp_ids:
                            supp_ids.append(ev.evidence_id)
                        supporting_sources.add(ev.source_id or ev.chunk_id)

            # Fallback to C4/C5 relationship if D1/D2 not available
            if not nli and not cons:
                if ev.relationship in (MatchRelationship.SUPPORTS.value, "supports"):
                    supp_ids.append(ev.evidence_id)
                    supporting_sources.add(ev.source_id or ev.chunk_id)
                elif ev.relationship in (MatchRelationship.CONTRADICTS.value, "contradicts"):
                    contra_ids.append(ev.evidence_id)
                    contradicting_sources.add(ev.source_id or ev.chunk_id)
                elif ev.relationship in (MatchRelationship.PARTIALLY_SUPPORTS.value, "partially_supports"):
                    partial_evidence_ids.append(ev.evidence_id)

            # Record temporal details
            if ev.published_date or ev.effective_date:
                temporal_notes.append(
                    f"Evidence {ev.evidence_id} ({ev.doc_title or 'Doc'}): published={ev.published_date}, effective={ev.effective_date}."
                )

            # Record source authority details
            tier_str = "Tier 1 (Official Ministry / Gazette)" if ev.authority_tier == 1 else f"Tier {ev.authority_tier}"
            reliability_notes.append(f"{ev.doc_title or ev.source_id}: {tier_str}, reliability={ev.reliability_score:.2f}")

        # ── Step D: Decision Adjudication ─────────────────────────────────────

        # Determine source distinctness for corpus-level conflict analysis
        distinct_supporting = supporting_sources - contradicting_sources
        distinct_contradicting = contradicting_sources - supporting_sources

        if self.config.use_authority_aware_corroboration:
            supp_auths = {
                self._resolve_publishing_authority_key(ev)
                for ev in eligible_evidence
                if ev.evidence_id in supp_ids
            }
            contra_auths = {
                self._resolve_publishing_authority_key(ev)
                for ev in eligible_evidence
                if ev.evidence_id in contra_ids
            }
            supp_doc_hashes = {
                ev.content_hash for ev in eligible_evidence
                if ev.evidence_id in supp_ids and ev.content_hash
            }
            contra_doc_hashes = {
                ev.content_hash for ev in eligible_evidence
                if ev.evidence_id in contra_ids and ev.content_hash
            }
            supp_has_unknown_only = supp_auths == {"unknown_authority"}
            contra_has_unknown_only = contra_auths == {"unknown_authority"}
            eff_supp_count = 0 if supp_has_unknown_only else len(supp_auths - contra_auths)
            if supp_doc_hashes and len(supp_doc_hashes) == 1 and len(supp_auths) > 1:
                eff_supp_count = 1
            eff_contra_count = 0 if contra_has_unknown_only else len(contra_auths - supp_auths)
            if contra_doc_hashes and len(contra_doc_hashes) == 1 and len(contra_auths) > 1:
                eff_contra_count = 1
        else:
            eff_supp_count = len(supporting_sources)
            eff_contra_count = len(contradicting_sources)

        # 0. Condition-Specific Exclusion Precedence:
        # If an official evidence passage establishes an explicit condition-specific disqualification or statutory exclusion
        # that directly refutes the claim's asserted eligibility, condition, or entitlement (e.g. correspondence/distance education,
        # other scholarships, polytechnic diploma without Class XII, non-shareable senior citizen top-up cover):
        # The specific statutory disqualification strictly dominates over any general affirmative background entitlement!
        if self.config.enable_exclusion_precedence and has_exclusion_rule_triggered:
            cat = DecisionCategory.CONTRADICTED
            reasons.append(DecisionReason.OFFICIAL_EXCLUSION_RULE_TRIGGERED)
            if has_nli_contradiction:
                reasons.append(DecisionReason.DIRECT_NLI_CONTRADICTION)
            else:
                reasons.append(DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH)
            strength = 0.85

        # 1. High-severity unresolved cross-evidence conflict between official documents
        elif has_unresolved_high_conflict and self.config.high_severity_conflict_blocks_support:
            cat = DecisionCategory.CONFLICTING_EVIDENCE
            reasons.append(DecisionReason.SOURCE_CONFLICT_UNRESOLVED)
            reasons.append(DecisionReason.HIGH_SEVERITY_CONTRADICTION)
            strength = 0.80

        # 2. Both strong support and strong contradiction from genuinely distinct official sources
        elif supp_ids and contra_ids and len(distinct_supporting) > 0 and len(distinct_contradicting) > 0:
            # Check if contradicting sources are purely undated general portal pages (e.g. NSP_ALL_SCHEMES)
            # while supporting sources are authoritative scheme guidelines or official scheme FAQs.
            # Missing dates must NOT silently become evidence of contemporaneous conflict.
            contra_has_dated_or_primary = any(
                any(
                    ev.evidence_id == eid
                    and (
                        ev.published_date
                        or ev.effective_date
                        or (ev.doc_title and "guidelines" in ev.doc_title.lower())
                        or (ev.authority_tier == 1 and ev.doc_title and "faq" in ev.doc_title.lower())
                    )
                    for ev in eligible_evidence
                )
                for eid in contra_ids
            )

            # If all contradicting sources are undated general portals while supporting sources are
            # verified scheme guidelines/FAQs:
            if not contra_has_dated_or_primary and len(supp_ids) >= 1:
                cat = DecisionCategory.SUPPORTED
                reasons.append(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE)
                if has_numerical_match:
                    reasons.append(DecisionReason.NUMERICAL_AND_RULE_CONSISTENT)
                reasons.append(DecisionReason.TEMPORALLY_CURRENT)
                strength = 0.78
            # Contradiction dominance check: if an official source establishes a direct NLI contradiction
            # specifically refuting the claim premise (e.g. BENCH-JAY-004 where seniors 70+ top-up
            # cannot be shared with under-70 family members), while the supporting source is merely general
            # background text, the specific refutation dominates UNLESS an exact numerical match confirms the claim amount.
            elif has_nli_contradiction and not has_nli_entailment and not has_numerical_match:
                cat = DecisionCategory.CONTRADICTED
                reasons.append(DecisionReason.DIRECT_NLI_CONTRADICTION)
                strength = 0.82
            elif has_numerical_mismatch and not has_numerical_match:
                cat = DecisionCategory.CONTRADICTED
                reasons.append(DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH)
                strength = 0.80
            elif has_numerical_match and not has_numerical_mismatch and not has_nli_contradiction:
                cat = DecisionCategory.SUPPORTED
                reasons.append(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE)
                reasons.append(DecisionReason.NUMERICAL_AND_RULE_CONSISTENT)
                reasons.append(DecisionReason.TEMPORALLY_CURRENT)
                strength = 0.80
            else:
                cat = DecisionCategory.CONFLICTING_EVIDENCE
                reasons.append(DecisionReason.SOURCE_CONFLICT_UNRESOLVED)
                unresolved_conflicts.append(
                    f"Corpus contains both supporting sources ({', '.join(distinct_supporting)}) "
                    f"and refuting sources ({', '.join(distinct_contradicting)})."
                )
                strength = 0.75

        # 2b. Same source containing both support and apparent mismatch across different clauses
        elif supp_ids and contra_ids:
            # If the same official document contains a chunk that specifically supports the claim,
            # and another chunk that did not match (e.g. different vertical or loan ceiling),
            # corroboration takes precedence unless a direct contradiction specifically refutes the claim.
            if has_numerical_match and not has_numerical_mismatch:
                cat = DecisionCategory.SUPPORTED
                reasons.append(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE)
                reasons.append(DecisionReason.NUMERICAL_AND_RULE_CONSISTENT)
                reasons.append(DecisionReason.TEMPORALLY_CURRENT)
                strength = 0.78
            elif (has_nli_entailment or has_numerical_match) and not has_nli_contradiction:
                cat = DecisionCategory.SUPPORTED
                reasons.append(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE)
                if has_numerical_match:
                    reasons.append(DecisionReason.NUMERICAL_AND_RULE_CONSISTENT)
                reasons.append(DecisionReason.TEMPORALLY_CURRENT)
                strength = 0.75
            elif (has_nli_contradiction or has_numerical_mismatch) and (
                (not has_nli_entailment and not has_numerical_match)
                or (
                    self.config.enable_evidence_grounded_numeric_precedence
                    and has_numerical_mismatch
                    and not has_numerical_match
                )
            ):
                cat = DecisionCategory.CONTRADICTED
                if has_nli_contradiction:
                    reasons.append(DecisionReason.DIRECT_NLI_CONTRADICTION)
                if has_numerical_mismatch:
                    reasons.append(DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH)
                if self.config.enable_evidence_grounded_numeric_precedence and has_nli_entailment:
                    reasons.append(DecisionReason.EVIDENCE_GROUNDED_NUMERIC_PRECEDENCE)
                    reasons.append(DecisionReason.IRRELEVANT_NLI_ENTAILMENT_DISCOUNTED)
                strength = 0.80
            else:
                cat = DecisionCategory.PARTIALLY_SUPPORTED
                reasons.append(DecisionReason.PARTIAL_PREDICATE_MATCH)
                strength = 0.65

        # 3. Direct refutation dominates (NLI contradiction or numerical mismatch)
        elif contra_ids and not supp_ids:
            cat = DecisionCategory.CONTRADICTED
            if has_nli_contradiction:
                reasons.append(DecisionReason.DIRECT_NLI_CONTRADICTION)
            if has_numerical_mismatch:
                reasons.append(DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH)
            if not reasons:
                reasons.append(DecisionReason.DIRECT_NLI_CONTRADICTION)

            # Confidence assessment
            base_str = 0.75
            if eff_contra_count >= 2:
                reasons.append(DecisionReason.MULTI_SOURCE_CORROBORATION)
                base_str += 0.12
            if any(ev.authority_tier == 1 for ev in eligible_evidence if ev.evidence_id in contra_ids):
                base_str += 0.08
            strength = min(0.95, base_str)

        # 4. Direct corroboration dominates (NLI entailment or consistency match)
        elif supp_ids and not contra_ids:
            # Check for partial qualifiers
            if partial_evidence_ids and not (has_nli_entailment and has_numerical_match):
                cat = DecisionCategory.PARTIALLY_SUPPORTED
                reasons.append(DecisionReason.PARTIAL_PREDICATE_MATCH)
                base_str = 0.60
            else:
                cat = DecisionCategory.SUPPORTED
                reasons.append(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE)
                if has_numerical_match:
                    reasons.append(DecisionReason.NUMERICAL_AND_RULE_CONSISTENT)
                supp_evs = [ev for ev in eligible_evidence if ev.evidence_id in supp_ids]
                has_confirmed_temporal = any(
                    ev.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE.value
                    for ev in supp_evs
                )
                has_undetermined_temporal = any(
                    ev.temporal_status == TemporalStatus.TEMPORAL_UNDETERMINED.value
                    for ev in supp_evs
                )
                if not self.config.require_confirmed_temporal_for_current_reason or has_confirmed_temporal:
                    reasons.append(DecisionReason.TEMPORALLY_CURRENT)
                if self.config.require_confirmed_temporal_for_current_reason and not has_confirmed_temporal:
                    limitations.append(
                        "Temporal applicability is undetermined (no verified publication or effective date in acquired official evidence); factual support is based on retrieved content only."
                    )
                elif self.config.require_confirmed_temporal_for_current_reason and has_undetermined_temporal:
                    limitations.append(
                        "One or more supporting passages lack verified publication or effective dates."
                    )

                base_str = 0.70
                if eff_supp_count >= 2:
                    reasons.append(DecisionReason.MULTI_SOURCE_CORROBORATION)
                    base_str += 0.15
                elif self.config.use_authority_aware_corroboration and len(supp_ids) >= 2:
                    limitations.append(
                        "Supporting passages originate from a single publishing authority or mirror; multi-source corroboration bonus was not awarded."
                    )
                if any(ev.authority_tier == 1 for ev in eligible_evidence if ev.evidence_id in supp_ids):
                    base_str += 0.08

            strength = min(0.95, base_str)

        # 5. Partially supported cases
        elif partial_evidence_ids or (supp_ids and partial_evidence_ids):
            cat = DecisionCategory.PARTIALLY_SUPPORTED
            reasons.append(DecisionReason.PARTIAL_PREDICATE_MATCH)
            if has_numerical_mismatch:
                reasons.append(DecisionReason.QUALIFIER_MISMATCH)
            strength = 0.58

        # 6. Fallback to Insufficient Evidence
        else:
            cat = DecisionCategory.INSUFFICIENT_EVIDENCE
            reasons.append(DecisionReason.NO_RELEVANT_EVIDENCE)
            limitations.append(
                "Retrieved passages did not provide conclusive logical entailment, numerical verification, or refutation."
            )
            strength = 0.30

        # Adjust strength for provenance or missing signals
        if nli_results is None:
            strength = max(0.05, strength - 0.05)
            limitations.append("D1 NLI verification was not executed or produced no results.")
        if not consistency_results:
            limitations.append("D2 numerical consistency check identified no comparable factual entities.")

        # Extract key quotes from primary evidence
        target_ids = supp_ids or contra_ids or partial_evidence_ids or [ev.evidence_id for ev in eligible_evidence[:1]]
        for ev in eligible_evidence:
            if ev.evidence_id in target_ids and ev.evidence_text:
                q_text = ev.evidence_text.strip()
                if len(q_text) > self.config.max_quote_length:
                    q_text = q_text[: self.config.max_quote_length - 3] + "..."
                key_quotes.append(f'"{q_text}" (from {ev.doc_title or ev.source_id})')
                if len(key_quotes) >= self.config.max_key_quotes_per_claim:
                    break

        return self._build_claim_decision(
            claim_id=claim_id,
            claim_text=claim_text,
            category=cat,
            strength=round(strength, 4),
            reasons=reasons,
            supp_ids=supp_ids,
            contra_ids=contra_ids,
            key_quotes=key_quotes,
            temporal_notes=temporal_notes,
            reliability_notes=reliability_notes,
            unresolved_conflicts=unresolved_conflicts,
            limitations=limitations,
            evidence_context=list(eligible_evidence),
        )

    # ── D8.4: Structured Explanation Generator ─────────────────────────────────

    def generate_explanation(
        self,
        decision: ClaimDecision,
        evidence_context: Sequence[EligibleEvidence],
    ) -> str:
        """
        Synthesize an evidence-linked, auditable textual explanation of the decision.
        """
        cat_str = decision.category.value
        ev_by_id = {e.evidence_id: e for e in evidence_context}

        parts: list[str] = []
        parts.append(f"Verification Assessment: {cat_str} (Decision Strength: {decision.decision_strength:.2f}).")

        # Explain the core justification
        if decision.category == DecisionCategory.SUPPORTED:
            parts.append(
                f"The claim '{decision.claim_text}' is corroborated by official government evidence."
            )
            if DecisionReason.MULTI_SOURCE_CORROBORATION in decision.reasons:
                parts.append("Corroborated independently across multiple authoritative official sources.")
        elif decision.category == DecisionCategory.CONTRADICTED:
            parts.append(
                f"The claim '{decision.claim_text}' is refuted by official evidence."
            )
            if DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH in decision.reasons:
                parts.append("Numerical figures or eligibility parameters directly conflict with scheme provisions.")
        elif decision.category == DecisionCategory.PARTIALLY_SUPPORTED:
            parts.append(
                f"The claim '{decision.claim_text}' is partially verified by evidence, but contains unverified or mismatched qualifiers."
            )
        elif decision.category == DecisionCategory.CONFLICTING_EVIDENCE:
            parts.append(
                f"Official sources present unresolved conflicting information regarding '{decision.claim_text}'."
            )
        elif decision.category == DecisionCategory.TEMPORALLY_UNDETERMINED:
            parts.append(
                f"Temporal applicability for '{decision.claim_text}' cannot be determined under current evaluation criteria."
            )
        else:
            parts.append(
                f"Evidence is insufficient to confirm or refute the claim '{decision.claim_text}'."
            )

        # Citations: Supporting Evidence
        if decision.supporting_evidence_ids:
            cited_sources: list[str] = []
            for eid in decision.supporting_evidence_ids[:3]:
                ev = ev_by_id.get(eid)
                if ev:
                    loc = f"p. {ev.start_page}" if ev.start_page else f"chunk {ev.chunk_id[:8]}"
                    cited_sources.append(f"'{ev.doc_title or ev.source_id}' ({loc})")
            if cited_sources:
                parts.append(f"Supporting sources: {', '.join(cited_sources)}.")

        # Citations: Contradicting Evidence
        if decision.contradicting_evidence_ids:
            contra_sources: list[str] = []
            for eid in decision.contradicting_evidence_ids[:3]:
                ev = ev_by_id.get(eid)
                if ev:
                    loc = f"p. {ev.start_page}" if ev.start_page else f"chunk {ev.chunk_id[:8]}"
                    contra_sources.append(f"'{ev.doc_title or ev.source_id}' ({loc})")
            if contra_sources:
                parts.append(f"Refuting sources: {', '.join(contra_sources)}.")

        # Key quotes
        if decision.key_quotes:
            parts.append(f"Official excerpt: {decision.key_quotes[0]}")

        # Temporal and Unresolved conflict notes
        if decision.temporal_considerations:
            parts.append(f"Temporal context: {decision.temporal_considerations[0]}")
        if decision.unresolved_conflicts:
            parts.append(f"Conflict: {decision.unresolved_conflicts[0]}")

        return " ".join(parts)

    @staticmethod
    def _resolve_publishing_authority_key(ev: EligibleEvidence) -> str:
        """
        Derive a conservative publishing-authority identity for EXT-OFFICIAL-V1.
        - Collapses known same-authority mirrors (e.g. a state MSME portal and its
          *.s3waas.gov.in mirror sharing the identical publisher segment in doc_title).
        - Does NOT assume all s3waas.gov.in sites share one authority.
        - Returns 'unknown_authority' when neither domain nor publisher title exists.
        """
        from urllib.parse import urlparse
        domain = ""
        if ev.source_url:
            try:
                host = (urlparse(str(ev.source_url)).hostname or "").lower().strip()
                if host.startswith("www."):
                    host = host[4:]
                domain = host
            except Exception:
                domain = ""

        title = (ev.doc_title or "").strip()
        if "|" in title:
            segs = [s.strip() for s in title.split("|") if s.strip()]
            pub_segs = [s.lower() for s in segs[1:] if s.lower() not in ("india", "government of india")]
            if pub_segs:
                return f"publisher:{' | '.join(pub_segs)}"

        if domain:
            return f"domain:{domain}"
        if ev.source_id and not ev.source_id.startswith("EXT_"):
            return f"source:{ev.source_id.lower()}"
        return "unknown_authority"

    def _build_claim_decision(
        self,
        claim_id: str,
        claim_text: str,
        category: DecisionCategory,
        strength: float,
        reasons: Sequence[DecisionReason],
        supp_ids: Sequence[str],
        contra_ids: Sequence[str],
        key_quotes: Sequence[str],
        temporal_notes: Sequence[str],
        reliability_notes: Sequence[str],
        unresolved_conflicts: Sequence[str],
        limitations: Sequence[str],
        evidence_context: Sequence[EligibleEvidence],
    ) -> ClaimDecision:
        """Internal helper to construct ClaimDecision and generate its explanation."""
        draft = ClaimDecision(
            claim_id=claim_id,
            claim_text=claim_text,
            category=category,
            decision_strength=strength,
            reasons=tuple(reasons),
            supporting_evidence_ids=tuple(supp_ids),
            contradicting_evidence_ids=tuple(contra_ids),
            key_quotes=tuple(key_quotes),
            temporal_considerations=tuple(temporal_notes),
            source_reliability_notes=tuple(reliability_notes),
            unresolved_conflicts=tuple(unresolved_conflicts),
            limitations=tuple(limitations),
            explanation="",
        )
        explanation = self.generate_explanation(draft, evidence_context)
        return ClaimDecision(
            claim_id=claim_id,
            claim_text=claim_text,
            category=category,
            decision_strength=strength,
            reasons=tuple(reasons),
            supporting_evidence_ids=tuple(supp_ids),
            contradicting_evidence_ids=tuple(contra_ids),
            key_quotes=tuple(key_quotes),
            temporal_considerations=tuple(temporal_notes),
            source_reliability_notes=tuple(reliability_notes),
            unresolved_conflicts=tuple(unresolved_conflicts),
            limitations=tuple(limitations),
            explanation=explanation,
        )

    # ── Overall Answer-Level Aggregation ──────────────────────────────────────

    @staticmethod
    def _has_critical_attribute_contradiction(claim_decisions: Sequence[ClaimDecision]) -> bool:
        """
        Return True when a contradicted claim refutes an essential quantitative or
        exclusion attribute of the same connected proposition as supported secondary clauses.
        Preserves PARTIALLY_SUPPORTED for genuinely independent mixed claims.
        """
        critical_reasons = {
            DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH,
            DecisionReason.EVIDENCE_GROUNDED_NUMERIC_PRECEDENCE,
            DecisionReason.OFFICIAL_EXCLUSION_RULE_TRIGGERED,
        }
        contradicted_critical = [
            d for d in claim_decisions
            if d.category == DecisionCategory.CONTRADICTED
            and any(r in critical_reasons for r in d.reasons)
        ]
        if not contradicted_critical:
            return False

        supported = [d for d in claim_decisions if d.category == DecisionCategory.SUPPORTED]
        if not supported:
            return False

        stopwords = {"scheme", "under", "provides", "eligible", "benefits", "financial", "assistance", "farmers", "families", "india", "government"}
        qualifier_cues = ("instalment", "installment", "equal", "transferred", "bank", "direct", "dbt", "annual", "yearly")

        def _tokens(text: str) -> set[str]:
            import re
            return {t for t in re.findall(r"[a-z0-9\-]{4,}", (text or "").lower()) if t not in stopwords}

        for cd in contradicted_critical:
            c_toks = _tokens(cd.claim_text)
            for sd in supported:
                s_low = (sd.claim_text or "").lower()
                s_toks = _tokens(sd.claim_text)
                if (c_toks & s_toks) and any(cue in s_low for cue in qualifier_cues):
                    return True
        return False

    def decide_overall(
        self,
        claim_decisions: Sequence[ClaimDecision],
    ) -> OverallAnswerDecision:
        """
        Synthesize claim-level determinations into an overall answer-level assessment.
        """
        if not claim_decisions:
            return OverallAnswerDecision(
                category=DecisionCategory.INSUFFICIENT_EVIDENCE,
                claims_breakdown={},
                total_claims=0,
                decision_strength=0.0,
                summary="No factual claims were evaluated for this answer.",
                unresolved_conflicts_count=0,
                limitations=("Zero claims were submitted for verification.",),
            )

        breakdown: dict[str, int] = {cat.value: 0 for cat in DecisionCategory}
        total_strength = 0.0
        conflicts_count = 0
        limitations_set: set[str] = set()

        for cd in claim_decisions:
            cat_name = cd.category.value
            breakdown[cat_name] = breakdown.get(cat_name, 0) + 1
            total_strength += cd.decision_strength
            conflicts_count += len(cd.unresolved_conflicts)
            for lim in cd.limitations:
                limitations_set.add(lim)

        n_claims = len(claim_decisions)
        avg_strength = round(total_strength / n_claims, 4)

        n_supported = breakdown[DecisionCategory.SUPPORTED.value]
        n_contradicted = breakdown[DecisionCategory.CONTRADICTED.value]
        n_partial = breakdown[DecisionCategory.PARTIALLY_SUPPORTED.value]
        n_insufficient = breakdown[DecisionCategory.INSUFFICIENT_EVIDENCE.value]
        n_conflicting = breakdown[DecisionCategory.CONFLICTING_EVIDENCE.value]
        n_temporal = breakdown[DecisionCategory.TEMPORALLY_UNDETERMINED.value]

        # Determine overall category
        if n_conflicting > 0 and n_conflicting >= (n_claims / 2):
            overall_cat = DecisionCategory.CONFLICTING_EVIDENCE
        elif n_contradicted == n_claims:
            overall_cat = DecisionCategory.CONTRADICTED
        elif n_supported == n_claims:
            overall_cat = DecisionCategory.SUPPORTED
        elif n_temporal == n_claims:
            overall_cat = DecisionCategory.TEMPORALLY_UNDETERMINED
        elif n_insufficient == n_claims:
            overall_cat = DecisionCategory.INSUFFICIENT_EVIDENCE
        elif n_supported > 0 and n_contradicted > 0:
            if self.config.enable_critical_claim_aggregation and self._has_critical_attribute_contradiction(claim_decisions):
                overall_cat = DecisionCategory.CONTRADICTED
            else:
                overall_cat = DecisionCategory.PARTIALLY_SUPPORTED
        elif self.config.enable_calibrated_multiclause_aggregation and n_supported > 0 and n_contradicted == 0 and n_conflicting == 0 and (n_supported / n_claims) >= 0.60:
            # Calibrated Multi-Clause Aggregation (OPT-2):
            # When the majority of extracted sub-claims (>= 60%) are definitively SUPPORTED,
            # with 0 contradicted, 0 conflicting, and secondary sub-claims are partially supported or unmentioned/insufficient,
            # synthesize overall as SUPPORTED to prevent over-conservative compound dilution.
            overall_cat = DecisionCategory.SUPPORTED
        elif n_supported > 0 and n_contradicted == 0 and n_conflicting == 0 and n_partial == 0 and (n_supported / n_claims) >= 0.70:
            # Multi-Passage Complementary Corroboration (Track B):
            # When the vast majority of extracted sub-claims (>= 70%) are definitively SUPPORTED across complementary
            # retrieved passages with 0 contradictions, 0 partial caveats, and 0 conflicts,
            # synthesize as SUPPORTED rather than compound dilution to PARTIALLY_SUPPORTED.
            overall_cat = DecisionCategory.SUPPORTED
        elif n_supported > 0:
            overall_cat = DecisionCategory.PARTIALLY_SUPPORTED
        elif n_contradicted > 0:
            overall_cat = DecisionCategory.CONTRADICTED
        elif n_partial > 0:
            overall_cat = DecisionCategory.PARTIALLY_SUPPORTED
        elif n_temporal > 0:
            overall_cat = DecisionCategory.TEMPORALLY_UNDETERMINED
        else:
            overall_cat = DecisionCategory.INSUFFICIENT_EVIDENCE

        # Overall summary text
        summary_parts = [
            f"Overall Answer Verification: {overall_cat.value} across {n_claims} atomic factual claim(s).",
            f"Breakdown: {n_supported} supported, {n_contradicted} contradicted, "
            f"{n_partial} partially supported, {n_insufficient} insufficient evidence, "
            f"{n_conflicting} conflicting, {n_temporal} temporally undetermined.",
            f"Average decision strength: {avg_strength:.2f}.",
        ]
        if conflicts_count > 0:
            summary_parts.append(f"Identified {conflicts_count} unresolved evidence conflict(s).")

        return OverallAnswerDecision(
            category=overall_cat,
            claims_breakdown=breakdown,
            total_claims=n_claims,
            decision_strength=avg_strength,
            summary=" ".join(summary_parts),
            unresolved_conflicts_count=conflicts_count,
            limitations=tuple(sorted(limitations_set)),
        )

    # ── Signal Bundle Evaluator (High-Level Gateway) ───────────────────────────

    def evaluate_bundle(
        self,
        bundle: VerificationSignalBundle,
        reference_date: Optional[str] = None,
    ) -> ClaimDecision:
        """
        Evaluate a complete VerificationSignalBundle for a single claim.
        """
        if bundle is None:
            raise InvalidDecisionInputError("VerificationSignalBundle cannot be None.")

        claim_id = bundle.claim_id
        claim_text = bundle.claim_text

        ranked_evidence = list(bundle.ranked_evidence.ranked_evidence) if bundle.ranked_evidence else []
        if not ranked_evidence and bundle.matches:
            ranked_evidence = list(bundle.matches)

        all_evaluated = self.evaluate_evidence_eligibility(
            ranked_evidence=ranked_evidence,
            temporal_results=bundle.temporal_results,
            source_reliability=bundle.source_reliability_results,
            provenance_results=bundle.provenance_results,
            reference_date=reference_date,
        )

        eligible = [e for e in all_evaluated if e.is_eligible]

        # Aggregate synthesis if not provided
        synthesis = None
        if hasattr(bundle, "synthesis"):
            synthesis = getattr(bundle, "synthesis")

        return self.decide_claim(
            claim_id=claim_id,
            claim_text=claim_text,
            eligible_evidence=eligible,
            all_evaluated_evidence=all_evaluated,
            nli_results=bundle.nli_results,
            consistency_results=bundle.consistency_results,
            temporal_results=bundle.temporal_results,
            contradiction_result=bundle.contradiction_result,
            synthesis=synthesis,
            reference_date=reference_date,
        )


# ── Process Singleton & Convenience Functions ─────────────────────────────────

_DECISION_ENGINE_INSTANCE: Optional[EvidenceAwareDecisionEngine] = None


def get_decision_engine(config: Optional[DecisionConfig] = None) -> EvidenceAwareDecisionEngine:
    """Retrieve or initialize the process-level singleton EvidenceAwareDecisionEngine."""
    global _DECISION_ENGINE_INSTANCE
    if _DECISION_ENGINE_INSTANCE is None or config is not None:
        _DECISION_ENGINE_INSTANCE = EvidenceAwareDecisionEngine(config=config)
    return _DECISION_ENGINE_INSTANCE


def make_final_decision(
    bundle: VerificationSignalBundle,
    reference_date: Optional[str] = None,
    config: Optional[DecisionConfig] = None,
) -> ClaimDecision:
    """Convenience functional interface to evaluate a verification signal bundle."""
    engine = get_decision_engine(config)
    return engine.evaluate_bundle(bundle=bundle, reference_date=reference_date)
