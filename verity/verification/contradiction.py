"""
verity/verification/contradiction.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
D4 – Cross-Evidence Contradiction Analysis Module.

Examines multiple evidence passages and their independent verification signals
(from C4 matcher, C5 ranker, D1 NLI, D2 consistency, and D3 temporal validation)
to identify cross-passage disagreements, numerical conflicts, polarity contradictions,
and policy version discrepancies.

Design Principles
-----------------
- **Deterministic & Explainable**: Pure rule-based comparison; zero LLMs or model downloads.
- **Cross-Claim Isolation**: Evidence items are strictly partitioned by claim ID;
  cross-claim mixing raises typed exceptions.
- **Temporal Awareness**: Distinguishes authentic simultaneous policy conflicts from
  legitimate historical changes between superseded document versions.
- **Missing Signal Grace**: Graciously handles missing D1, D2, or D3 signals without
  treating absence of evidence as negative proof.
- **Non-Adjudication**: Identifies and explains discrepancies without prematurely
  deciding which government document is legally authoritative or true.

Public API
----------
  ConflictType                – Enum of contradiction categories.
  ConflictSeverity            – Enum of conflict impact levels (HIGH, MEDIUM, LOW, UNDETERMINED).
  EvidenceConflict            – Immutable representation of a single cross-evidence conflict.
  ContradictionAnalysisResult – Summary container of all conflicts detected for a claim.
  ContradictionAnalyzer       – Engine performing pairwise and aggregate contradiction analysis.
  analyze_contradictions      – Analyze conflicts across multiple evidence passages for a claim.
  analyze_contradictions_batch– Batch analyze multiple claims and evidence sets.
  get_contradiction_analyzer  – Process-level singleton factory.
  ContradictionError          – Base exception for contradiction analysis failures.
  InvalidContradictionInputError – Raised on invalid or malformed inputs.
  MismatchedClaimError        – Raised when evidence belonging to different claims is mixed.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from verity.verification.fact_extractor import (
    Fact,
    FactExtractor,
    FactType,
    extract_facts,
)
from verity.verification.temporal import (
    TemporalStatus,
    TemporalValidationResult,
    TemporalValidator,
)

if TYPE_CHECKING:
    from verity.claims.matcher import ClaimEvidenceMatch
    from verity.retrieval.ranker import RankedEvidence, RankedEvidenceSet
    from verity.schemas import Claim
    from verity.verification.consistency import ConsistencyResult
    from verity.verification.nli import NLIResult

logger = logging.getLogger(__name__)


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class ContradictionError(Exception):
    """Base exception for contradiction analysis failures."""


class InvalidContradictionInputError(ContradictionError):
    """Raised when input evidence, claims, or signals are malformed."""


class MismatchedClaimError(ContradictionError):
    """Raised when evidence items belonging to different claims are mixed without grouping."""


# ── Conflict Types & Severity Enums ───────────────────────────────────────────

class ConflictType(str, Enum):
    """
    Categories of cross-evidence disagreement and contradiction.
    """

    NUMERICAL_CONFLICT = "NUMERICAL_CONFLICT"
    DATE_CONFLICT = "DATE_CONFLICT"
    ELIGIBILITY_CONFLICT = "ELIGIBILITY_CONFLICT"
    POLARITY_CONFLICT = "POLARITY_CONFLICT"
    NLI_CONFLICT = "NLI_CONFLICT"
    POLICY_VERSION_CONFLICT = "POLICY_VERSION_CONFLICT"
    SOURCE_CONTENT_CONFLICT = "SOURCE_CONTENT_CONFLICT"
    UNRESOLVED_CONFLICT = "UNRESOLVED_CONFLICT"


class ConflictSeverity(str, Enum):
    """
    Impact level of a detected discrepancy.
    """

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNDETERMINED = "UNDETERMINED"


# ── Result Models ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EvidenceConflict:
    """
    Immutable representation of a detected conflict between evidence passages or signals.

    Attributes
    ----------
    conflict_id        : Unique deterministic identifier for this conflict.
    claim_id           : ID of the evaluated claim.
    conflict_type      : Category of conflict (:class:`ConflictType`).
    severity           : Assigned severity level (:class:`ConflictSeverity`).
    evidence_ids       : IDs of the conflicting evidence passages.
    source_ids         : Source document IDs associated with the evidence.
    descriptions       : Text excerpts or summaries from the conflicting passages.
    conflicting_values : Extracted conflicting values mapped by evidence_id.
    reference_date     : Evaluation reference date (or None).
    temporal_statuses  : Temporal status for each evidence passage.
    explanation        : Human-readable explanation of why this is a conflict.
    metadata           : Additional diagnostic and provenance metadata.
    """

    conflict_id: str
    claim_id: str
    conflict_type: ConflictType
    severity: ConflictSeverity
    evidence_ids: list[str]
    source_ids: list[str]
    descriptions: list[str]
    conflicting_values: dict[str, Any]
    reference_date: str | None
    temporal_statuses: dict[str, str]
    explanation: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a standard dictionary."""
        return {
            "conflict_id": self.conflict_id,
            "claim_id": self.claim_id,
            "conflict_type": self.conflict_type.value,
            "severity": self.severity.value,
            "evidence_ids": list(self.evidence_ids),
            "source_ids": list(self.source_ids),
            "descriptions": list(self.descriptions),
            "conflicting_values": dict(self.conflicting_values),
            "reference_date": self.reference_date,
            "temporal_statuses": dict(self.temporal_statuses),
            "explanation": self.explanation,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ContradictionAnalysisResult:
    """
    Immutable summary of cross-evidence contradiction analysis for a single claim.

    Attributes
    ----------
    claim_id         : ID of the evaluated claim.
    conflicts        : List of all detected :class:`EvidenceConflict` instances.
    conflict_count   : Total number of conflicts detected.
    unresolved_count : Number of conflicts classified as UNRESOLVED_CONFLICT or UNDETERMINED severity.
    analysis_status  : Summary status ('NO_CONFLICTS', 'CONFLICTS_DETECTED',
                       'HISTORICAL_DIFFERENCES_ONLY', 'UNRESOLVED_DISCREPANCIES').
    evidence_ids     : IDs of all evidence passages analyzed.
    metadata         : Additional diagnostic and pipeline metadata.
    """

    claim_id: str
    conflicts: list[EvidenceConflict]
    conflict_count: int
    unresolved_count: int
    analysis_status: str
    evidence_ids: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a standard dictionary."""
        return {
            "claim_id": self.claim_id,
            "conflicts": [c.to_dict() for c in self.conflicts],
            "conflict_count": self.conflict_count,
            "unresolved_count": self.unresolved_count,
            "analysis_status": self.analysis_status,
            "evidence_ids": list(self.evidence_ids),
            "metadata": dict(self.metadata),
        }


# ── Contradiction Analyzer Engine ─────────────────────────────────────────────

class ContradictionAnalyzer:
    """
    Deterministic cross-evidence contradiction analysis engine.
    """

    def __init__(
        self,
        extractor: FactExtractor | None = None,
        temporal_validator: TemporalValidator | None = None,
        enable_phase_aware_contradiction_handling: bool = True,
    ) -> None:
        self.extractor = extractor or FactExtractor()
        self.temporal_validator = temporal_validator or TemporalValidator()
        self.enable_phase_aware_contradiction_handling = enable_phase_aware_contradiction_handling

    def analyze(
        self,
        claim: Any,
        evidence_items: Sequence[Any],
        nli_results: Sequence[Any] | None = None,
        consistency_results: Sequence[Any] | None = None,
        temporal_results: Sequence[Any] | None = None,
        reference_date: str | None = None,
    ) -> ContradictionAnalysisResult:
        """
        Analyze multiple evidence passages and associated verification signals for a claim.

        Parameters
        ----------
        claim               : Claim model, ExtractedClaim, or text string.
        evidence_items      : Sequence of RankedEvidence, ClaimEvidenceMatch, dicts, or passages.
        nli_results         : Optional sequence of D1 NLIResult instances.
        consistency_results : Optional sequence of D2 ConsistencyResult instances.
        temporal_results    : Optional sequence of D3 TemporalValidationResult instances.
        reference_date      : Evaluation reference date (e.g. '2024-04-01').
        """
        claim_id, claim_text = self._extract_claim_info(claim)

        if evidence_items is None:
            raise InvalidContradictionInputError("evidence_items cannot be None.")

        # Flatten RankedEvidenceSet if passed
        if hasattr(evidence_items, "ranked_evidence"):
            raw_ev_list = list(getattr(evidence_items, "ranked_evidence"))
        elif isinstance(evidence_items, (list, tuple)):
            raw_ev_list = list(evidence_items)
        else:
            raw_ev_list = [evidence_items]

        if not raw_ev_list:
            return ContradictionAnalysisResult(
                claim_id=claim_id,
                conflicts=[],
                conflict_count=0,
                unresolved_count=0,
                analysis_status="NO_CONFLICTS",
                evidence_ids=[],
                metadata={"empty_input": True},
            )

        # Standardize and deduplicate evidence items by evidence_id
        standardized_evs: list[dict[str, Any]] = []
        seen_ev_ids: set[str] = set()
        target_claim_id: str | None = claim_id if claim_id else None

        for ev in raw_ev_list:
            ev_info = self._standardize_evidence(ev, claim_id)
            ev_id = ev_info["evidence_id"]

            # Claim isolation check
            ev_claim_id = ev_info.get("claim_id")
            if ev_claim_id:
                if target_claim_id is None:
                    target_claim_id = ev_claim_id
                elif ev_claim_id != target_claim_id:
                    raise MismatchedClaimError(
                        f"Evidence '{ev_id}' belongs to claim '{ev_claim_id}', "
                        f"which does not match target claim '{target_claim_id}'."
                    )

            if ev_id in seen_ev_ids:
                logger.warning("Duplicate evidence ID '%s' encountered; skipping duplicate.", ev_id)
                continue
            seen_ev_ids.add(ev_id)
            standardized_evs.append(ev_info)

        final_claim_id = target_claim_id or claim_id

        # Map auxiliary signals by evidence_id
        nli_map = self._map_by_evidence_id(nli_results)
        d2_map = self._map_by_evidence_id(consistency_results)
        d3_map = self._map_by_evidence_id(temporal_results)

        # Pre-extract facts and temporal statuses for each evidence item
        for ev in standardized_evs:
            ev_id = ev["evidence_id"]

            # Facts: use D2 facts or extract
            if ev_id in d2_map:
                ev["facts"] = [
                    comp.evidence_fact for comp in d2_map[ev_id].comparisons
                    if comp.evidence_fact is not None
                ]
            else:
                ev["facts"] = self.extractor.extract(ev["text"])

            # Temporal status: use D3 or run temporal validator
            if ev_id in d3_map:
                ev["temporal_result"] = d3_map[ev_id]
                ev["temporal_status"] = d3_map[ev_id].temporal_status.value
            else:
                t_res = self.temporal_validator.validate(
                    evidence=ev,
                    reference_date=reference_date,
                    claim=claim,
                )
                ev["temporal_result"] = t_res
                ev["temporal_status"] = t_res.temporal_status.value

        conflicts: list[EvidenceConflict] = []
        conflict_idx = 0

        # ── 1. Signal Disagreements (Single Evidence Item) ────────────────────
        conflict_idx = self._check_single_evidence_signal_conflicts(
            standardized_evs=standardized_evs,
            nli_map=nli_map,
            claim_id=claim_id,
            reference_date=reference_date,
            conflicts=conflicts,
            start_idx=conflict_idx,
        )

        # ── 2. Pairwise Cross-Evidence Comparisons ────────────────────────────
        n = len(standardized_evs)
        for i in range(n):
            for j in range(i + 1, n):
                ev_a = standardized_evs[i]
                ev_b = standardized_evs[j]

                conflict_idx = self._compare_evidence_pair(
                    ev_a=ev_a,
                    ev_b=ev_b,
                    nli_map=nli_map,
                    claim_id=claim_id,
                    reference_date=reference_date,
                    conflicts=conflicts,
                    start_idx=conflict_idx,
                )

        # Summary statistics
        unresolved_count = sum(
            1 for c in conflicts
            if c.conflict_type == ConflictType.UNRESOLVED_CONFLICT or c.severity == ConflictSeverity.UNDETERMINED
        )
        high_or_med = sum(1 for c in conflicts if c.severity in (ConflictSeverity.HIGH, ConflictSeverity.MEDIUM))
        low_only = sum(1 for c in conflicts if c.severity == ConflictSeverity.LOW)

        if not conflicts:
            overall_status = "NO_CONFLICTS"
        elif high_or_med > 0:
            overall_status = "CONFLICTS_DETECTED"
        elif low_only > 0 and unresolved_count == 0:
            overall_status = "HISTORICAL_DIFFERENCES_ONLY"
        else:
            overall_status = "UNRESOLVED_DISCREPANCIES"

        return ContradictionAnalysisResult(
            claim_id=final_claim_id,
            conflicts=conflicts,
            conflict_count=len(conflicts),
            unresolved_count=unresolved_count,
            analysis_status=overall_status,
            evidence_ids=[ev["evidence_id"] for ev in standardized_evs],
            metadata={
                "evidence_count": len(standardized_evs),
                "has_nli_signals": bool(nli_map),
                "has_d2_signals": bool(d2_map),
                "has_d3_signals": bool(d3_map),
            },
        )

    # ── Signal Disagreement Checker ───────────────────────────────────────────

    def _check_single_evidence_signal_conflicts(
        self,
        standardized_evs: list[dict[str, Any]],
        nli_map: dict[str, Any],
        claim_id: str,
        reference_date: str | None,
        conflicts: list[EvidenceConflict],
        start_idx: int,
    ) -> int:
        idx = start_idx
        for ev in standardized_evs:
            ev_id = ev["evidence_id"]
            c4_rel = ev.get("relationship")

            if ev_id in nli_map and c4_rel is not None:
                nli_res = nli_map[ev_id]
                d1_label = getattr(nli_res, "predicted_label", None)
                d1_label_val = getattr(d1_label, "value", str(d1_label)) if d1_label else ""
                c4_rel_str = str(getattr(c4_rel, "value", c4_rel)).upper()

                # C4 SUPPORTS vs D1 CONTRADICTION
                if "SUPPORT" in c4_rel_str and "CONTRADICT" in d1_label_val:
                    idx += 1
                    conflicts.append(
                        EvidenceConflict(
                            conflict_id=f"conf-nli-{idx}",
                            claim_id=claim_id,
                            conflict_type=ConflictType.NLI_CONFLICT,
                            severity=ConflictSeverity.HIGH,
                            evidence_ids=[ev_id],
                            source_ids=[ev.get("source_id") or ""],
                            descriptions=[ev.get("text", "")[:120]],
                            conflicting_values={
                                f"{ev_id}_c4": c4_rel_str,
                                f"{ev_id}_d1": d1_label_val,
                            },
                            reference_date=reference_date,
                            temporal_statuses={ev_id: ev["temporal_status"]},
                            explanation=(
                                f"Direct verification signal contradiction on evidence '{ev_id}': "
                                f"C4 matcher assigned '{c4_rel_str}' while D1 NLI predicted '{d1_label_val}'."
                            ),
                            metadata={"confidence_nli": getattr(nli_res, "confidence", None)},
                        )
                    )

                # C4 CONTRADICTS vs D1 ENTAILMENT
                elif "CONTRADICT" in c4_rel_str and "ENTAIL" in d1_label_val:
                    idx += 1
                    conflicts.append(
                        EvidenceConflict(
                            conflict_id=f"conf-nli-{idx}",
                            claim_id=claim_id,
                            conflict_type=ConflictType.NLI_CONFLICT,
                            severity=ConflictSeverity.HIGH,
                            evidence_ids=[ev_id],
                            source_ids=[ev.get("source_id") or ""],
                            descriptions=[ev.get("text", "")[:120]],
                            conflicting_values={
                                f"{ev_id}_c4": c4_rel_str,
                                f"{ev_id}_d1": d1_label_val,
                            },
                            reference_date=reference_date,
                            temporal_statuses={ev_id: ev["temporal_status"]},
                            explanation=(
                                f"Direct verification signal contradiction on evidence '{ev_id}': "
                                f"C4 matcher assigned '{c4_rel_str}' while D1 NLI predicted '{d1_label_val}'."
                            ),
                            metadata={"confidence_nli": getattr(nli_res, "confidence", None)},
                        )
                    )

        return idx

    # ── Pairwise Cross-Evidence Comparison ────────────────────────────────────

    def _compare_evidence_pair(
        self,
        ev_a: dict[str, Any],
        ev_b: dict[str, Any],
        nli_map: dict[str, Any],
        claim_id: str,
        reference_date: str | None,
        conflicts: list[EvidenceConflict],
        start_idx: int,
    ) -> int:
        idx = start_idx
        ev_id_a, ev_id_b = ev_a["evidence_id"], ev_b["evidence_id"]
        src_id_a, src_id_b = ev_a.get("source_id") or "", ev_b.get("source_id") or ""
        t_stat_a, t_stat_b = ev_a["temporal_status"], ev_b["temporal_status"]

        # Check temporal supersession relationship
        is_superseded_pair = (
            t_stat_a == TemporalStatus.SUPERSEDED.value
            or t_stat_b == TemporalStatus.SUPERSEDED.value
            or (ev_a.get("supersedes_source_id") and ev_a.get("supersedes_source_id") == src_id_b)
            or (ev_b.get("supersedes_source_id") and ev_b.get("supersedes_source_id") == src_id_a)
        )

        # Check temporal policy phase evolution (different publication/effective dates, academic years, or version labels)
        t_res_a = ev_a.get("temporal_result")
        t_res_b = ev_b.get("temporal_result")
        pub_a = str(ev_a.get("published_date") or getattr(t_res_a, "published_date", None) or "")[:4]
        pub_b = str(ev_b.get("published_date") or getattr(t_res_b, "published_date", None) or "")[:4]
        eff_a = str(ev_a.get("effective_date") or getattr(t_res_a, "effective_date", None) or "")[:4]
        eff_b = str(ev_b.get("effective_date") or getattr(t_res_b, "effective_date", None) or "")[:4]
        ay_a = str(ev_a.get("academic_year") or ev_a.get("metadata", {}).get("academic_year") or "")[:4]
        ay_b = str(ev_b.get("academic_year") or ev_b.get("metadata", {}).get("academic_year") or "")[:4]
        ver_a = str(ev_a.get("version_label") or getattr(t_res_a, "version_label", None) or "").lower()
        ver_b = str(ev_b.get("version_label") or getattr(t_res_b, "version_label", None) or "").lower()

        year_a = pub_a if pub_a.isdigit() else (eff_a if eff_a.isdigit() else (ay_a if ay_a.isdigit() else None))
        year_b = pub_b if pub_b.isdigit() else (eff_b if eff_b.isdigit() else (ay_b if ay_b.isdigit() else None))
        has_chronological_diff = bool(year_a and year_b and year_a != year_b)

        is_different_phase = bool(
            src_id_a != src_id_b
            and (
                has_chronological_diff
                or (
                    ver_a
                    and ver_b
                    and ver_a != ver_b
                    and (
                        "2.0" in ver_a or "2.0" in ver_b
                        or "revised" in ver_a or "revised" in ver_b
                        or "current" in ver_a or "current" in ver_b
                        or "faq" in ver_a or "faq" in ver_b
                        or "guideline" in ver_a or "guideline" in ver_b
                    )
                )
            )
        )

        # Gate phase-aware contradiction handling
        if not self.enable_phase_aware_contradiction_handling:
            is_different_phase = False

        has_missing_dates = bool(
            (not pub_a and not eff_a and not ay_a)
            or (not pub_b and not eff_b and not ay_b)
        )

        both_valid_active = (
            t_stat_a == TemporalStatus.VALID_AT_REFERENCE_DATE.value
            and t_stat_b == TemporalStatus.VALID_AT_REFERENCE_DATE.value
            and not has_missing_dates
        )
        has_undetermined_temporal = (
            has_missing_dates
            or t_stat_a in (TemporalStatus.TEMPORAL_UNDETERMINED.value, TemporalStatus.TEMPORAL_CONFLICT.value)
            or t_stat_b in (TemporalStatus.TEMPORAL_UNDETERMINED.value, TemporalStatus.TEMPORAL_CONFLICT.value)
        )

        # ── A. Numerical / Quantitative Conflicts ─────────────────────────────
        facts_a: list[Fact] = ev_a.get("facts", [])
        facts_b: list[Fact] = ev_b.get("facts", [])

        for fa in facts_a:
            if fa.fact_type not in (FactType.CURRENCY, FactType.PERCENTAGE, FactType.QUANTITY):
                continue

            for fb in facts_b:
                if fb.fact_type != fa.fact_type or fa.normalized_unit != fb.normalized_unit:
                    continue

                # Context similarity: ensure both numbers refer to the same concept
                if not self._are_contexts_comparable(fa.context_text, fb.context_text):
                    continue

                # Compare values
                if fa.normalized_value is not None and fb.normalized_value is not None:
                    if not math.isclose(float(fa.normalized_value), float(fb.normalized_value), rel_tol=1e-4):
                        idx += 1
                        # Determine severity and conflict type based on temporal status and source relationship
                        if is_superseded_pair:
                            c_type = ConflictType.POLICY_VERSION_CONFLICT
                            sev = ConflictSeverity.LOW
                            expl = (
                                f"Historical policy change between '{src_id_a}' ({fa.original_text}) and "
                                f"'{src_id_b}' ({fb.original_text}). Discrepancy is accounted for by policy version supersession."
                            )
                        elif is_different_phase:
                            c_type = ConflictType.POLICY_VERSION_CONFLICT
                            sev = ConflictSeverity.LOW
                            expl = (
                                f"Policy phase evolution between '{src_id_a}' ({fa.original_text}) and "
                                f"'{src_id_b}' ({fb.original_text}). Discrepancy reflects chronological scheme expansion."
                            )
                        elif both_valid_active:
                            c_type = ConflictType.NUMERICAL_CONFLICT
                            sev = ConflictSeverity.HIGH
                            expl = (
                                f"Simultaneously active sources disagree on {fa.fact_type.value}: "
                                f"'{src_id_a}' specifies {fa.original_text} while '{src_id_b}' specifies {fb.original_text}."
                            )
                        elif has_undetermined_temporal:
                            c_type = ConflictType.UNRESOLVED_CONFLICT
                            sev = ConflictSeverity.UNDETERMINED
                            expl = (
                                f"Numerical difference ({fa.original_text} vs {fb.original_text}) detected, "
                                f"but temporal applicability of sources is undetermined."
                            )
                        else:
                            c_type = ConflictType.NUMERICAL_CONFLICT
                            sev = ConflictSeverity.MEDIUM
                            expl = f"Numerical conflict between '{src_id_a}' and '{src_id_b}': {fa.original_text} vs {fb.original_text}."

                        conflicts.append(
                            EvidenceConflict(
                                conflict_id=f"conf-num-{idx}",
                                claim_id=claim_id,
                                conflict_type=c_type,
                                severity=sev,
                                evidence_ids=[ev_id_a, ev_id_b],
                                source_ids=[src_id_a, src_id_b],
                                descriptions=[ev_a.get("text", "")[:100], ev_b.get("text", "")[:100]],
                                conflicting_values={ev_id_a: fa.normalized_value, ev_id_b: fb.normalized_value},
                                reference_date=reference_date,
                                temporal_statuses={ev_id_a: t_stat_a, ev_id_b: t_stat_b},
                                explanation=expl,
                                metadata={"unit": fa.normalized_unit},
                            )
                        )

        # ── B. Date Conflicts ─────────────────────────────────────────────────
        for fa in facts_a:
            if fa.fact_type not in (FactType.DATE, FactType.YEAR):
                continue
            for fb in facts_b:
                if fb.fact_type != fa.fact_type:
                    continue
                if not self._are_contexts_comparable(fa.context_text, fb.context_text):
                    continue

                if fa.normalized_value is not None and fb.normalized_value is not None:
                    if str(fa.normalized_value) != str(fb.normalized_value):
                        idx += 1
                        if is_superseded_pair:
                            c_type = ConflictType.POLICY_VERSION_CONFLICT
                            sev = ConflictSeverity.LOW
                            expl = f"Date difference ({fa.original_text} vs {fb.original_text}) between superseded versions."
                        elif is_different_phase:
                            c_type = ConflictType.POLICY_VERSION_CONFLICT
                            sev = ConflictSeverity.LOW
                            expl = f"Chronological phase date evolution between '{src_id_a}' ({fa.original_text}) and '{src_id_b}' ({fb.original_text})."
                        elif both_valid_active:
                            c_type = ConflictType.DATE_CONFLICT
                            sev = ConflictSeverity.MEDIUM
                            expl = f"Active sources state conflicting dates: '{src_id_a}' states {fa.original_text} while '{src_id_b}' states {fb.original_text}."
                        else:
                            c_type = ConflictType.UNRESOLVED_CONFLICT
                            sev = ConflictSeverity.UNDETERMINED
                            expl = f"Date discrepancy ({fa.original_text} vs {fb.original_text}) with unconfirmed temporal status."

                        conflicts.append(
                            EvidenceConflict(
                                conflict_id=f"conf-date-{idx}",
                                claim_id=claim_id,
                                conflict_type=c_type,
                                severity=sev,
                                evidence_ids=[ev_id_a, ev_id_b],
                                source_ids=[src_id_a, src_id_b],
                                descriptions=[ev_a.get("text", "")[:100], ev_b.get("text", "")[:100]],
                                conflicting_values={ev_id_a: fa.normalized_value, ev_id_b: fb.normalized_value},
                                reference_date=reference_date,
                                temporal_statuses={ev_id_a: t_stat_a, ev_id_b: t_stat_b},
                                explanation=expl,
                            )
                        )

        # ── C. Eligibility / Polarity Conflicts ───────────────────────────────
        for fa in facts_a:
            if fa.fact_type != FactType.POLARITY:
                continue
            for fb in facts_b:
                if fb.fact_type != FactType.POLARITY or fa.normalized_unit != fb.normalized_unit:
                    continue
                if not self._are_contexts_comparable(fa.context_text, fb.context_text):
                    continue

                if fa.polarity is not None and fb.polarity is not None and fa.polarity != fb.polarity:
                    idx += 1
                    pred = fa.normalized_unit or "eligibility rule"
                    if is_superseded_pair:
                        c_type = ConflictType.POLICY_VERSION_CONFLICT
                        sev = ConflictSeverity.LOW
                        expl = f"Policy amendment changed '{pred}' rule from '{fa.original_text}' to '{fb.original_text}'."
                    elif is_different_phase:
                        c_type = ConflictType.POLICY_VERSION_CONFLICT
                        sev = ConflictSeverity.LOW
                        expl = f"Policy phase evolution for '{pred}' between '{src_id_a}' ({fa.original_text}) and '{src_id_b}' ({fb.original_text})."
                    elif both_valid_active:
                        c_type = ConflictType.ELIGIBILITY_CONFLICT
                        sev = ConflictSeverity.HIGH
                        expl = (
                            f"Contradictory eligibility rules between active sources for '{pred}': "
                            f"'{src_id_a}' asserts {fa.original_text} (polarity={fa.polarity}) while "
                            f"'{src_id_b}' asserts {fb.original_text} (polarity={fb.polarity})."
                        )
                    else:
                        c_type = ConflictType.POLARITY_CONFLICT
                        sev = ConflictSeverity.MEDIUM
                        expl = f"Polarity conflict for '{pred}': '{fa.original_text}' vs '{fb.original_text}'."

                    conflicts.append(
                        EvidenceConflict(
                            conflict_id=f"conf-pol-{idx}",
                            claim_id=claim_id,
                            conflict_type=c_type,
                            severity=sev,
                            evidence_ids=[ev_id_a, ev_id_b],
                            source_ids=[src_id_a, src_id_b],
                            descriptions=[ev_a.get("text", "")[:100], ev_b.get("text", "")[:100]],
                            conflicting_values={ev_id_a: fa.polarity, ev_id_b: fb.polarity},
                            reference_date=reference_date,
                            temporal_statuses={ev_id_a: t_stat_a, ev_id_b: t_stat_b},
                            explanation=expl,
                        )
                    )

        # ── D. NLI Entailment vs Contradiction Across Passages ─────────────────
        if ev_id_a in nli_map and ev_id_b in nli_map:
            nli_a = nli_map[ev_id_a]
            nli_b = nli_map[ev_id_b]
            lbl_a = getattr(getattr(nli_a, "predicted_label", None), "value", "")
            lbl_b = getattr(getattr(nli_b, "predicted_label", None), "value", "")

            if (lbl_a == "ENTAILMENT" and lbl_b == "CONTRADICTION") or (lbl_a == "CONTRADICTION" and lbl_b == "ENTAILMENT"):
                idx += 1
                if is_superseded_pair:
                    c_type = ConflictType.POLICY_VERSION_CONFLICT
                    sev = ConflictSeverity.LOW
                    expl = (
                        f"Opposing NLI verification signals ({lbl_a} vs {lbl_b}) across passages, "
                        f"accounted for by policy version supersession."
                    )
                elif is_different_phase:
                    c_type = ConflictType.POLICY_VERSION_CONFLICT
                    sev = ConflictSeverity.LOW
                    expl = (
                        f"Opposing verification signals ({lbl_a} vs {lbl_b}) across chronological policy phases "
                        f"between '{src_id_a}' and '{src_id_b}'."
                    )
                elif both_valid_active:
                    c_type = ConflictType.SOURCE_CONTENT_CONFLICT
                    sev = ConflictSeverity.HIGH
                    expl = (
                        f"Direct substantive conflict: passage '{ev_id_a}' entails the claim "
                        f"while passage '{ev_id_b}' contradicts the claim."
                    )
                else:
                    c_type = ConflictType.NLI_CONFLICT
                    sev = ConflictSeverity.MEDIUM
                    expl = f"Opposing NLI verification predictions ({lbl_a} vs {lbl_b}) across evidence passages."

                conflicts.append(
                    EvidenceConflict(
                        conflict_id=f"conf-cross-nli-{idx}",
                        claim_id=claim_id,
                        conflict_type=c_type,
                        severity=sev,
                        evidence_ids=[ev_id_a, ev_id_b],
                        source_ids=[src_id_a, src_id_b],
                        descriptions=[ev_a.get("text", "")[:100], ev_b.get("text", "")[:100]],
                        conflicting_values={ev_id_a: lbl_a, ev_id_b: lbl_b},
                        reference_date=reference_date,
                        temporal_statuses={ev_id_a: t_stat_a, ev_id_b: t_stat_b},
                        explanation=expl,
                    )
                )

        return idx

    # ── Context Comparison Helper ─────────────────────────────────────────────

    def _are_contexts_comparable(self, ctx_a: str, ctx_b: str) -> bool:
        """
        Check if two fact contexts describe the same domain concept.
        """
        if not ctx_a or not ctx_b:
            return True

        import re
        # Check jurisdictional distinction (Central scheme baseline vs. State top-up additions)
        state_markers = ("state government", "state top-up", "state top up", "state share", "state contribution", "state bonus", "state addition", "rythu", "kalia")
        a_is_state = any(m in ctx_a.lower() for m in state_markers)
        b_is_state = any(m in ctx_b.lower() for m in state_markers)
        if a_is_state != b_is_state:
            # One passage is specifically about state top-up additions, the other is not
            return False

        # Check income ceiling vs benefit subsidy/payout distinction
        income_markers = ("income", "ceiling", "creamy layer", "annual income", "turnover", "earning", "income of")
        payout_markers = ("subsidy", "assistance", "grant", "installment", "disbursed", "payout", "stipend", "financial assistance", "scholarship amount")
        a_is_income = any(m in ctx_a.lower() for m in income_markers)
        b_is_income = any(m in ctx_b.lower() for m in income_markers)
        a_is_payout = any(m in ctx_a.lower() for m in payout_markers)
        b_is_payout = any(m in ctx_b.lower() for m in payout_markers)
        if (a_is_income and not a_is_payout and b_is_payout and not b_is_income) or (b_is_income and not b_is_payout and a_is_payout and not a_is_income):
            # One fact is an eligibility income ceiling, the other is an assistance payout amount
            return False

        # Check macro total budget/target vs per-beneficiary rate distinction
        macro_markers = ("crore", "budget", "outlay", "total expenditure", "total allocation", "budgetary outlay")
        micro_markers = ("per family", "per year", "per month", "per connection", "per student", "per annum", "per house", "per ews", "per beneficiary")
        a_is_macro = any(m in ctx_a.lower() for m in macro_markers)
        b_is_macro = any(m in ctx_b.lower() for m in macro_markers)
        a_is_micro = any(m in ctx_a.lower() for m in micro_markers)
        b_is_micro = any(m in ctx_b.lower() for m in micro_markers)
        if (a_is_macro and not a_is_micro and b_is_micro and not b_is_macro) or (b_is_macro and not b_is_micro and a_is_micro and not a_is_macro):
            # One fact is an aggregate macro budget outlay, the other is a per-unit entitlement rate
            return False

        # Check itemized sub-component vs aggregate package distinction
        sub_markers = ("security deposit", "cylinder deposit", "deposit of cylinder", "pressure regulator", "lpg hose", "domestic gas consumer card", "dgcc", "installation charges", "demonstration charges", "inspection charges", "inspection/ installation")
        pkg_markers = ("financial assistance", "cash assistance", "total assistance", "assistance covers", "assistance for pmuy", "assistance package", "per connection")
        a_is_sub = any(m in ctx_a.lower() for m in sub_markers)
        b_is_sub = any(m in ctx_b.lower() for m in sub_markers)
        a_is_pkg = any(m in ctx_a.lower() for m in pkg_markers)
        b_is_pkg = any(m in ctx_b.lower() for m in pkg_markers)
        if (a_is_sub and not a_is_pkg and b_is_pkg and not b_is_sub) or (b_is_sub and not b_is_pkg and a_is_pkg and not a_is_sub):
            # One fact is an itemized sub-clause breakdown, the other is an aggregate package
            return False

        # Check package variant scope (e.g. 14.2 kg vs 5 kg cylinder)
        a_14 = "14.2" in ctx_a.lower()
        b_5 = "5 kg" in ctx_b.lower() or "5kg" in ctx_b.lower()
        b_14 = "14.2" in ctx_b.lower()
        a_5 = "5 kg" in ctx_a.lower() or "5kg" in ctx_a.lower()
        if (a_14 and not a_5 and b_5 and not b_14) or (b_14 and not b_5 and a_5 and not a_14):
            return False

        tokens_a = set(re.findall(r'[a-zA-Z0-9]+', ctx_a.lower()))
        tokens_b = set(re.findall(r'[a-zA-Z0-9]+', ctx_b.lower()))

        # Normalize frequency synonyms
        freq_syns = {"annual", "annually", "yearly", "year"}
        if tokens_a.intersection(freq_syns) and tokens_b.intersection(freq_syns):
            return True

        # Check for shared key concept tokens
        key_tokens = {
            "benefit", "grant", "subsidy", "installment", "threshold", "income",
            "land", "hectare", "acre", "farmer", "taxpayer", "eligible", "age",
            "pension", "scholarship", "loan", "ceiling", "limit",
        }
        common_keys = (tokens_a.intersection(key_tokens)).intersection(tokens_b.intersection(key_tokens))
        if common_keys:
            return True

        # Fallback: check general token overlap
        stopwords = {
            "the", "a", "an", "is", "was", "are", "were", "of", "to", "in", "for",
            "with", "on", "at", "by", "from", "and", "or", "as", "be", "has", "have",
        }
        meaningful_a = tokens_a - stopwords
        meaningful_b = tokens_b - stopwords
        if not meaningful_a or not meaningful_b:
            return True

        overlap = len(meaningful_a.intersection(meaningful_b))
        return overlap >= 1

    # ── Helpers for Input Normalization ───────────────────────────────────────

    def _standardize_evidence(self, ev: Any, claim_id: str) -> dict[str, Any]:
        """Convert various evidence models/dicts into a uniform dictionary."""
        if isinstance(ev, dict):
            ev_id = str(ev.get("evidence_id") or ev.get("id") or "")
            src_id = ev.get("source_id") or ev.get("metadata", {}).get("source_id")
            text = ev.get("evidence_text") or ev.get("text") or ""
            cid = ev.get("claim_id") or claim_id
            rel = ev.get("relationship")
            meta = dict(ev.get("metadata", {}))
            sup = ev.get("supersedes_source_id") or meta.get("supersedes_source_id")
            pub = ev.get("published_date") or meta.get("published_date")
            eff = ev.get("effective_date") or meta.get("effective_date")
            ver = ev.get("version_label") or meta.get("version_label")
        else:
            ev_id = str(getattr(ev, "evidence_id", None) or getattr(ev, "id", "") or "")
            meta = dict(getattr(ev, "metadata", {}))
            src_id = getattr(ev, "source_id", None) or meta.get("source_id")
            text = getattr(ev, "evidence_text", None) or getattr(ev, "text", "")
            cid = getattr(ev, "claim_id", None) or claim_id
            rel = getattr(ev, "relationship", None)
            sup = getattr(ev, "supersedes_source_id", None) or meta.get("supersedes_source_id")
            pub = getattr(ev, "published_date", None) or meta.get("published_date")
            eff = getattr(ev, "effective_date", None) or meta.get("effective_date")
            ver = getattr(ev, "version_label", None) or meta.get("version_label")

        return {
            "evidence_id": ev_id,
            "source_id": src_id,
            "text": text,
            "claim_id": cid,
            "relationship": rel,
            "supersedes_source_id": sup,
            "published_date": pub,
            "effective_date": eff,
            "version_label": ver,
            "metadata": meta,
        }

    def _extract_claim_info(self, claim: Any) -> tuple[str, str]:
        if claim is None:
            return ("", "")
        if isinstance(claim, str):
            clean = claim.strip()
            import re
            if re.match(r'^(?:claim|c|ans)[\-_][a-zA-Z0-9_\-]+$', clean, re.IGNORECASE):
                return (clean, clean)
            return ("", clean)
        if isinstance(claim, dict):
            text = claim.get("claim_text") or claim.get("text") or ""
            cid = claim.get("claim_id") or claim.get("id") or ""
            return (str(cid), str(text))
        text = getattr(claim, "claim_text", None) or getattr(claim, "text", "")
        cid = getattr(claim, "claim_id", None) or getattr(claim, "id", "")
        return (str(cid), str(text))

    def _map_by_evidence_id(self, sequence: Sequence[Any] | None) -> dict[str, Any]:
        result_map: dict[str, Any] = {}
        if not sequence:
            return result_map

        for item in sequence:
            eid = getattr(item, "evidence_id", None) or getattr(item, "id", None)
            if eid:
                result_map[str(eid)] = item
            elif isinstance(item, dict) and "evidence_id" in item:
                result_map[str(item["evidence_id"])] = item
        return result_map


# ── Global Singleton & Convenience Functions ──────────────────────────────────

_DEFAULT_ANALYZER: ContradictionAnalyzer | None = None


def get_contradiction_analyzer(
    reset: bool = False,
    enable_phase_aware_contradiction_handling: bool = True,
) -> ContradictionAnalyzer:
    """Return the singleton ContradictionAnalyzer instance."""
    global _DEFAULT_ANALYZER
    if (
        reset
        or _DEFAULT_ANALYZER is None
        or _DEFAULT_ANALYZER.enable_phase_aware_contradiction_handling != enable_phase_aware_contradiction_handling
    ):
        _DEFAULT_ANALYZER = ContradictionAnalyzer(
            enable_phase_aware_contradiction_handling=enable_phase_aware_contradiction_handling
        )
    return _DEFAULT_ANALYZER


def analyze_contradictions(
    claim: Any,
    evidence_items: Sequence[Any],
    nli_results: Sequence[Any] | None = None,
    consistency_results: Sequence[Any] | None = None,
    temporal_results: Sequence[Any] | None = None,
    reference_date: str | None = None,
    analyzer: ContradictionAnalyzer | None = None,
) -> ContradictionAnalysisResult:
    """
    Convenience function to analyze cross-evidence contradictions for a claim.
    """
    a = analyzer or get_contradiction_analyzer()
    return a.analyze(
        claim=claim,
        evidence_items=evidence_items,
        nli_results=nli_results,
        consistency_results=consistency_results,
        temporal_results=temporal_results,
        reference_date=reference_date,
    )


def analyze_contradictions_batch(
    items: Sequence[tuple[Any, Sequence[Any]]],
    reference_date: str | None = None,
    analyzer: ContradictionAnalyzer | None = None,
) -> list[ContradictionAnalysisResult]:
    """
    Convenience function to batch analyze contradictions for multiple (claim, evidence_list) pairs.
    """
    a = analyzer or get_contradiction_analyzer()
    return [
        a.analyze(claim=claim, evidence_items=ev_items, reference_date=reference_date)
        for claim, ev_items in items
    ]
