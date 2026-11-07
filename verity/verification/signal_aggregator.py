"""
verity/verification/signal_aggregator.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
D7 – Verification Signal Aggregation and Evidence Synthesis Module.

Combines available independent verification outputs (C4 matching, C5 ranking,
D1 NLI inference, D2 numerical consistency, D3 temporal validation, D4 contradiction
analysis, D5 source reliability, and D6 provenance validation) into a structured,
auditable claim-level assessment without producing final TRUE/FALSE verdicts or
trust probabilities.

Design Principles
-----------------
- **Preserve Independent Signals**: Does not collapse signals into a single score.
  Preserves each module's original probabilities, confidence scores, and labels.
- **Avoid Double-Counting**: Treats C5 ranking as an ordering over C4 matches, not an
  independent vote. Retains D4 cross-evidence conflict analysis as diagnostic synthesis,
  not an additional ballot.
- **Preserve Uncertainty & Explicit Absence**: Missing signals are reported explicitly
  (NOT_PROVIDED, NO_EVIDENCE, VALIDATION_FAILED) rather than defaulting to positive/negative.
- **Cross-Claim Isolation**: Enforces strict claim ID partition across all signals.
  Mismatched claim IDs raise typed exceptions.
- **Diagnostic Disagreements**: Identifies and explains disagreements between C4 semantic
  matching, D1 NLI, D2 numerical checks, D3 temporal validity, and D5/D6 reliability/provenance.
- **Non-Adjudication**: Summarizes the evidence landscape without declaring a final
  verdict or assuming majority rules.

Public API
----------
  DisagreementType            – Enum of inter-module disagreement categories.
  DisagreementSeverity        – Enum of diagnostic impact levels (HIGH, MEDIUM, LOW).
  MissingSignalReason         – Enum of reasons why a verification signal is absent.
  SignalAssociation           – Immutable mapping between a module result and claim/evidence/source.
  SignalDisagreement          – Structured record of divergence between module determinations.
  VerificationSignalBundle    – Container for all available verification signals for a single claim.
  ClaimEvidenceSynthesis      – Structured claim-level synthesis across all verification dimensions.
  SignalAggregatorConfig      – Configuration for signal aggregation and validation strictness.
  SignalAggregator            – Engine orchestrating signal association and synthesis.
  aggregate_claim_signals     – Aggregate and synthesize signals for a single claim.
  aggregate_claim_signals_batch – Batch aggregation preserving input ordering.
  get_signal_aggregator       – Process-level singleton factory.
  AggregatorError             – Base exception for aggregation failures.
  InvalidBundleInputError     – Raised on malformed, null, or invalid signal bundles.
  MismatchedClaimError        – Raised when signals from differing claims are bundled together.
  SignalAssociationError      – Raised on unresolvable signal association contradictions.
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
    ContradictionAnalysisResult,
    EvidenceConflict,
)
from verity.verification.nli import NLILabel, NLIResult
from verity.verification.provenance import (
    DocumentIntegrityStatus,
    FreshnessStatus,
    ProvenanceValidationResult,
    SourceIdentityStatus,
    TraceabilityStatus,
)
from verity.verification.source_reliability import (
    DocumentType,
    MetadataIntegrityStatus,
    ReliabilityLabel,
    SourceReliabilityResult,
)
from verity.verification.temporal import TemporalStatus, TemporalValidationResult

if TYPE_CHECKING:
    from verity.claims.extractor import ExtractedClaim
    from verity.schemas import Claim

logger = logging.getLogger(__name__)


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class AggregatorError(Exception):
    """Base exception for all D7 aggregation and evidence synthesis errors."""


class InvalidBundleInputError(AggregatorError):
    """Raised when a signal bundle or its constituent parameters are null or malformed."""


class MismatchedClaimError(AggregatorError):
    """Raised when signals associated with different claim IDs are mixed into one bundle."""


class SignalAssociationError(AggregatorError):
    """Raised when signals cannot be associated or contradict structural identifiers."""


# ── Enumerations ──────────────────────────────────────────────────────────────

class DisagreementType(str, Enum):
    """Categories of divergence detected between independent verification signals."""

    C4_VS_D1_CONTRADICTION = "c4_vs_d1_contradiction"
    C4_VS_D2_NUMERICAL_MISMATCH = "c4_vs_d2_numerical_mismatch"
    C4_VS_D2_MATCHING_FACTS = "c4_vs_d2_matching_facts"
    TEMPORAL_SUPERSEDED_EVIDENCE = "temporal_superseded_evidence"
    UNRESOLVED_CROSS_EVIDENCE_CONFLICT = "unresolved_cross_evidence_conflict"
    RELIABLE_SOURCE_BROKEN_PROVENANCE = "reliable_source_broken_provenance"
    RELIABLE_SOURCE_FINGERPRINT_MISMATCH = "reliable_source_fingerprint_mismatch"
    ASSOCIATION_INCONSISTENCY = "association_inconsistency"


class DisagreementSeverity(str, Enum):
    """Diagnostic importance or impact of an inter-module disagreement."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class MissingSignalReason(str, Enum):
    """Categorical explanation for the absence of a verification module's signal."""

    NOT_PROVIDED = "not_provided"
    NO_EVIDENCE = "no_evidence"
    VALIDATION_FAILED = "validation_failed"


# ── Structured Models ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SignalAssociation:
    """
    Immutable record linking a verification output to its claim, evidence, and source.

    Attributes
    ----------
    module_name  : Name of the generating module (e.g. 'C4_matcher', 'D1_nli').
    signal_type  : Semantic signal type (e.g. 'relationship', 'nli_label', 'consistency').
    claim_id     : Canonical claim ID this signal evaluates.
    evidence_id  : Evidence ID (or None if claim-level / source-level).
    chunk_id     : Underlying document chunk ID (or None).
    source_id    : Document source identifier (or None).
    status       : Association status ('associated', 'unassociated', 'mismatched').
    """

    module_name: str
    signal_type: str
    claim_id: str
    evidence_id: Optional[str] = None
    chunk_id: Optional[str] = None
    source_id: Optional[str] = None
    status: str = "associated"


@dataclass(frozen=True)
class SignalDisagreement:
    """
    Structured representation of a disagreement between independent verification signals.

    Attributes
    ----------
    disagreement_type : Categorical classification of the conflict.
    severity          : Diagnostic severity (HIGH, MEDIUM, LOW).
    involved_modules  : List of module names participating in the disagreement.
    evidence_id       : Evidence ID where disagreement occurred (or None).
    source_id         : Document source ID where disagreement occurred (or None).
    original_signals  : Dictionary of original raw values from the conflicting modules.
    explanation       : Clear narrative explaining why these signals diverge.
    """

    disagreement_type: DisagreementType
    severity: DisagreementSeverity
    involved_modules: list[str]
    evidence_id: Optional[str]
    source_id: Optional[str]
    original_signals: dict[str, Any]
    explanation: str


@dataclass
class VerificationSignalBundle:
    """
    Container aggregating all available verification outputs for a single claim.

    Partially populated bundles are fully supported; absent modules are explicitly
    recorded rather than fabricated.

    Attributes
    ----------
    claim                     : The evaluated claim object or text.
    claim_id                  : Canonical claim ID string (optional, extracted if omitted).
    claim_text                : Claim text (optional, extracted if omitted).
    matches                   : C4 ClaimEvidenceMatch results (or None).
    ranked_evidence           : C5 RankedEvidenceSet or sequence of RankedEvidence (or None).
    nli_results               : D1 NLIResult instances (or None).
    consistency_results       : D2 ConsistencyResult instances (or None).
    temporal_results          : D3 TemporalValidationResult instances (or None).
    contradiction_result      : D4 ContradictionAnalysisResult instance (or None).
    source_reliability_results: D5 SourceReliabilityResult instances (or None).
    provenance_results        : D6 ProvenanceValidationResult instances (or None).
    metadata                  : Additional caller-provided metadata dictionary.
    """

    claim: Union[str, ExtractedClaim, Claim]
    claim_id: Optional[str] = None
    claim_text: Optional[str] = None
    matches: Optional[Sequence[ClaimEvidenceMatch]] = None
    ranked_evidence: Optional[Union[RankedEvidenceSet, Sequence[RankedEvidence]]] = None
    nli_results: Optional[Sequence[NLIResult]] = None
    consistency_results: Optional[Sequence[ConsistencyResult]] = None
    temporal_results: Optional[Sequence[TemporalValidationResult]] = None
    contradiction_result: Optional[ContradictionAnalysisResult] = None
    source_reliability_results: Optional[Sequence[SourceReliabilityResult]] = None
    provenance_results: Optional[Sequence[ProvenanceValidationResult]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.claim is None:
            raise InvalidBundleInputError("Bundle claim cannot be None.")

        # Extract claim_id and claim_text if not explicitly provided
        extracted_id = getattr(self.claim, "id", None) or getattr(self.claim, "claim_id", None)
        extracted_text = getattr(self.claim, "text", None) or getattr(self.claim, "claim_text", None)

        if isinstance(self.claim, str):
            clean_str = self.claim.strip()
            if not clean_str:
                raise InvalidBundleInputError("Bundle claim string cannot be empty.")
            if not self.claim_text:
                self.claim_text = clean_str
            if not self.claim_id:
                self.claim_id = "claim-unspecified"
        else:
            if not self.claim_id and extracted_id:
                self.claim_id = str(extracted_id).strip()
            if not self.claim_text and extracted_text:
                self.claim_text = str(extracted_text).strip()

        if not self.claim_id:
            self.claim_id = "claim-unspecified"
        if not self.claim_text:
            self.claim_text = str(self.claim)


@dataclass(frozen=True)
class ClaimEvidenceSynthesis:
    """
    Shallow-immutable claim-level synthesis across all verification dimensions.

    Attributes
    ----------
    claim_id                      : ID of the evaluated factual claim.
    claim_text                    : Factual text of the evaluated claim.
    supporting_evidence           : List of evidence items categorized as SUPPORTS.
    contradicting_evidence        : List of evidence items categorized as CONTRADICTS.
    partially_supporting_evidence : List of evidence items categorized as PARTIALLY_SUPPORTS.
    not_relevant_evidence         : List of evidence items categorized as NOT_RELEVANT.
    insufficient_evidence         : List of evidence items categorized as INSUFFICIENT_EVIDENCE.
    nli_results                   : Raw D1 NLI outputs associated with this claim.
    consistency_results           : Raw D2 numerical and rule consistency outputs.
    temporal_results              : Raw D3 temporal and policy-version outputs.
    contradiction_result          : Raw D4 cross-evidence conflict analysis output (or None).
    source_reliability_results    : Raw D5 source reliability and authority outputs.
    provenance_results            : Raw D6 freshness and provenance validation outputs.
    signal_associations           : Explicit association trail for all attached signals.
    missing_signals               : Mapping of module name -> reason for absence.
    disagreements                 : List of structured inter-module disagreements detected.
    warnings                      : Diagnostic warnings for auditors.
    explanation                   : Readable narrative synthesis of the evidence landscape.
    metadata                      : Preserved metadata and diagnostic accounting.
    """

    claim_id: str
    claim_text: str
    supporting_evidence: list[Any]
    contradicting_evidence: list[Any]
    partially_supporting_evidence: list[Any]
    not_relevant_evidence: list[Any]
    insufficient_evidence: list[Any]
    nli_results: list[NLIResult]
    consistency_results: list[ConsistencyResult]
    temporal_results: list[TemporalValidationResult]
    contradiction_result: Optional[ContradictionAnalysisResult]
    source_reliability_results: list[SourceReliabilityResult]
    provenance_results: list[ProvenanceValidationResult]
    signal_associations: list[SignalAssociation]
    missing_signals: dict[str, str]
    disagreements: list[SignalDisagreement]
    warnings: list[str]
    explanation: str
    metadata: dict[str, Any]


# ── Configuration Model ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class SignalAggregatorConfig:
    """
    Configuration for verification signal aggregation and synthesis.

    Parameters
    ----------
    strict_claim_isolation : If True, any mismatched claim ID in auxiliary results raises
                            MismatchedClaimError; if False, mismatched items are filtered
                            with diagnostic warnings.
    detect_disagreements   : If True, evaluates cross-module divergences (C4 vs D1, C4 vs D2, etc.).
    record_associations    : If True, compiles full granular SignalAssociation records.
    """

    strict_claim_isolation: bool = True
    detect_disagreements: bool = True
    record_associations: bool = True


# ── Aggregator Engine ─────────────────────────────────────────────────────────

class SignalAggregator:
    """
    Orchestration engine synthesizing independent verification signals for factual claims.

    Parameters
    ----------
    config : Optional SignalAggregatorConfig.
    """

    def __init__(self, config: Optional[SignalAggregatorConfig] = None) -> None:
        self.config = config or SignalAggregatorConfig()

    def aggregate(self, bundle: VerificationSignalBundle) -> ClaimEvidenceSynthesis:
        """
        Synthesize all available signals in a VerificationSignalBundle into a ClaimEvidenceSynthesis.

        Parameters
        ----------
        bundle : Populated or partially populated VerificationSignalBundle.

        Returns
        -------
        ClaimEvidenceSynthesis : Complete immutable multi-dimensional synthesis.

        Raises
        ------
        InvalidBundleInputError : If bundle is None or invalid.
        MismatchedClaimError    : If signals belong to differing claims under strict isolation.
        """
        if bundle is None:
            raise InvalidBundleInputError("VerificationSignalBundle cannot be None.")

        claim_id = bundle.claim_id or "claim-unspecified"
        claim_text = bundle.claim_text or ""

        warnings: list[str] = []
        associations: list[SignalAssociation] = []
        missing_signals: dict[str, str] = {}

        # 1. Evidence Extraction & Grouping (C4 & C5)
        evidence_items, grouped, c4_c5_assocs, c4_c5_missing, c4_c5_warns = (
            self._process_evidence_and_grouping(bundle, claim_id)
        )
        associations.extend(c4_c5_assocs)
        missing_signals.update(c4_c5_missing)
        warnings.extend(c4_c5_warns)

        # 2. Auxiliary Signals Ingestion & Isolation (D1 - D6)
        nli_items, d1_assocs, d1_missing, d1_warns = self._process_nli(bundle, claim_id)
        associations.extend(d1_assocs)
        missing_signals.update(d1_missing)
        warnings.extend(d1_warns)

        consistency_items, d2_assocs, d2_missing, d2_warns = self._process_consistency(bundle, claim_id)
        associations.extend(d2_assocs)
        missing_signals.update(d2_missing)
        warnings.extend(d2_warns)

        temporal_items, d3_assocs, d3_missing, d3_warns = self._process_temporal(bundle, claim_id)
        associations.extend(d3_assocs)
        missing_signals.update(d3_missing)
        warnings.extend(d3_warns)

        contra_item, d4_assocs, d4_missing, d4_warns = self._process_contradiction(bundle, claim_id)
        associations.extend(d4_assocs)
        missing_signals.update(d4_missing)
        warnings.extend(d4_warns)

        reliability_items, d5_assocs, d5_missing, d5_warns = self._process_reliability(bundle, claim_id)
        associations.extend(d5_assocs)
        missing_signals.update(d5_missing)
        warnings.extend(d5_warns)

        provenance_items, d6_assocs, d6_missing, d6_warns = self._process_provenance(bundle, claim_id)
        associations.extend(d6_assocs)
        missing_signals.update(d6_missing)
        warnings.extend(d6_warns)

        # 3. Inter-Module Disagreement Detection
        disagreements: list[SignalDisagreement] = []
        if self.config.detect_disagreements:
            disagreements = self._detect_disagreements(
                claim_id=claim_id,
                evidence_items=evidence_items,
                nli_results=nli_items,
                consistency_results=consistency_items,
                temporal_results=temporal_items,
                contradiction_result=contra_item,
                reliability_results=reliability_items,
                provenance_results=provenance_items,
            )

        # 4. Human-Readable Explanation Construction
        explanation = self._build_synthesis_explanation(
            claim_id=claim_id,
            claim_text=claim_text,
            grouped=grouped,
            nli_results=nli_items,
            consistency_results=consistency_items,
            temporal_results=temporal_items,
            contradiction_result=contra_item,
            reliability_results=reliability_items,
            provenance_results=provenance_items,
            disagreements=disagreements,
            missing_signals=missing_signals,
        )

        # 5. Metadata & Provenance Accounting (Explicit Avoidance of Double-Counting)
        meta = dict(bundle.metadata)
        meta.update({
            "total_evidence_evaluated": len(evidence_items),
            "disagreement_count": len(disagreements),
            "double_counting_safeguards": {
                "c5_ranking": "Ordering utility over C4 matches; not counted as an independent truth vote.",
                "d4_contradiction": "Cross-evidence diagnostic synthesis; not counted as an independent vote.",
            },
        })

        return ClaimEvidenceSynthesis(
            claim_id=claim_id,
            claim_text=claim_text,
            supporting_evidence=grouped[MatchRelationship.SUPPORTS],
            contradicting_evidence=grouped[MatchRelationship.CONTRADICTS],
            partially_supporting_evidence=grouped[MatchRelationship.PARTIALLY_SUPPORTS],
            not_relevant_evidence=grouped[MatchRelationship.NOT_RELEVANT],
            insufficient_evidence=grouped[MatchRelationship.INSUFFICIENT_EVIDENCE],
            nli_results=nli_items,
            consistency_results=consistency_items,
            temporal_results=temporal_items,
            contradiction_result=contra_item,
            source_reliability_results=reliability_items,
            provenance_results=provenance_items,
            signal_associations=associations if self.config.record_associations else [],
            missing_signals=missing_signals,
            disagreements=disagreements,
            warnings=warnings,
            explanation=explanation,
            metadata=meta,
        )

    def aggregate_batch(
        self, bundles: Sequence[VerificationSignalBundle]
    ) -> list[ClaimEvidenceSynthesis]:
        """
        Aggregate a sequence of bundles, preserving exact input ordering.

        Parameters
        ----------
        bundles : Sequence of VerificationSignalBundle objects.

        Returns
        -------
        list[ClaimEvidenceSynthesis] : Synthesized results in matching order.
        """
        if not bundles:
            return []

        results: list[ClaimEvidenceSynthesis] = []
        for idx, bundle in enumerate(bundles):
            try:
                res = self.aggregate(bundle)
                results.append(res)
            except Exception as exc:
                logger.error("Failed to aggregate bundle at batch index %d: %s", idx, exc)
                raise
        return results

    # ── Internal Signal Processors ────────────────────────────────────────────

    def _process_evidence_and_grouping(
        self, bundle: VerificationSignalBundle, claim_id: str
    ) -> tuple[list[Any], dict[MatchRelationship, list[Any]], list[SignalAssociation], dict[str, str], list[str]]:
        """Extract evidence from C4 and C5, validate claim isolation, and group by relationship."""
        grouped: dict[MatchRelationship, list[Any]] = {
            MatchRelationship.SUPPORTS: [],
            MatchRelationship.CONTRADICTS: [],
            MatchRelationship.PARTIALLY_SUPPORTS: [],
            MatchRelationship.NOT_RELEVANT: [],
            MatchRelationship.INSUFFICIENT_EVIDENCE: [],
        }
        evidence_items: list[Any] = []
        assocs: list[SignalAssociation] = []
        missing: dict[str, str] = {}
        warns: list[str] = []

        seen_ev_ids: set[str] = set()

        # Handle C5 RankedEvidenceSet or sequence
        ranked_list: list[RankedEvidence] = []
        if bundle.ranked_evidence is not None:
            if isinstance(bundle.ranked_evidence, RankedEvidenceSet):
                ranked_list = list(bundle.ranked_evidence.ranked_evidence)
            elif isinstance(bundle.ranked_evidence, Sequence):
                ranked_list = list(bundle.ranked_evidence)

        # Handle C4 matches
        matches_list: list[ClaimEvidenceMatch] = list(bundle.matches or [])

        if not ranked_list and not matches_list:
            missing["C4_matcher"] = MissingSignalReason.NO_EVIDENCE.value
            missing["C5_ranker"] = MissingSignalReason.NO_EVIDENCE.value
            return evidence_items, grouped, assocs, missing, warns

        # Prefer RankedEvidence if available (carries rank and ranker score while preserving C4 match data)
        primary_list: Sequence[Any] = ranked_list if ranked_list else matches_list

        for item in primary_list:
            item_cid = getattr(item, "claim_id", None)
            if item_cid and item_cid != claim_id:
                msg = f"Claim ID mismatch in evidence item: expected '{claim_id}', found '{item_cid}'."
                if self.config.strict_claim_isolation:
                    raise MismatchedClaimError(msg)
                warns.append(msg)
                continue

            ev_id = getattr(item, "evidence_id", "")
            if ev_id in seen_ev_ids:
                # Deduplicate identical evidence IDs deterministically
                warns.append(f"Duplicate evidence ID '{ev_id}' omitted from primary grouping.")
                continue
            seen_ev_ids.add(ev_id)

            evidence_items.append(item)

            # Determine relationship
            rel = getattr(item, "relationship", MatchRelationship.INSUFFICIENT_EVIDENCE)
            if isinstance(rel, str):
                try:
                    rel = MatchRelationship(rel.upper())
                except ValueError:
                    rel = MatchRelationship.INSUFFICIENT_EVIDENCE

            grouped.setdefault(rel, []).append(item)

            # Build associations
            assocs.append(
                SignalAssociation(
                    module_name="C5_ranker" if isinstance(item, RankedEvidence) else "C4_matcher",
                    signal_type="relationship",
                    claim_id=claim_id,
                    evidence_id=ev_id,
                    chunk_id=getattr(item, "chunk_id", None),
                    source_id=getattr(item, "source_id", None),
                )
            )

        if not bundle.matches and ranked_list:
            missing["C4_matcher"] = MissingSignalReason.NOT_PROVIDED.value
        elif not bundle.ranked_evidence and matches_list:
            missing["C5_ranker"] = MissingSignalReason.NOT_PROVIDED.value

        return evidence_items, grouped, assocs, missing, warns

    def _process_nli(
        self, bundle: VerificationSignalBundle, claim_id: str
    ) -> tuple[list[NLIResult], list[SignalAssociation], dict[str, str], list[str]]:
        """Validate and isolate D1 NLI inference results."""
        items: list[NLIResult] = []
        assocs: list[SignalAssociation] = []
        missing: dict[str, str] = {}
        warns: list[str] = []

        if bundle.nli_results is None:
            missing["D1_nli"] = MissingSignalReason.NOT_PROVIDED.value
            return items, assocs, missing, warns

        for nli in bundle.nli_results:
            nli_cid = getattr(nli, "claim_id", None)
            if nli_cid and nli_cid != claim_id:
                msg = f"Claim ID mismatch in D1 NLI result: expected '{claim_id}', found '{nli_cid}'."
                if self.config.strict_claim_isolation:
                    raise MismatchedClaimError(msg)
                warns.append(msg)
                continue

            items.append(nli)
            assocs.append(
                SignalAssociation(
                    module_name="D1_nli",
                    signal_type="nli_label",
                    claim_id=claim_id,
                    evidence_id=getattr(nli, "evidence_id", None),
                    chunk_id=getattr(nli, "chunk_id", None),
                    source_id=getattr(nli, "metadata", {}).get("source_id") if isinstance(getattr(nli, "metadata", None), Mapping) else None,
                )
            )

        if not items and bundle.nli_results is not None:
            missing["D1_nli"] = MissingSignalReason.NO_EVIDENCE.value

        return items, assocs, missing, warns

    def _process_consistency(
        self, bundle: VerificationSignalBundle, claim_id: str
    ) -> tuple[list[ConsistencyResult], list[SignalAssociation], dict[str, str], list[str]]:
        """Validate and isolate D2 numerical and rule consistency results."""
        items: list[ConsistencyResult] = []
        assocs: list[SignalAssociation] = []
        missing: dict[str, str] = {}
        warns: list[str] = []

        if bundle.consistency_results is None:
            missing["D2_consistency"] = MissingSignalReason.NOT_PROVIDED.value
            return items, assocs, missing, warns

        for cons in bundle.consistency_results:
            cons_cid = getattr(cons, "claim_id", None)
            if cons_cid and cons_cid != claim_id:
                msg = f"Claim ID mismatch in D2 Consistency result: expected '{claim_id}', found '{cons_cid}'."
                if self.config.strict_claim_isolation:
                    raise MismatchedClaimError(msg)
                warns.append(msg)
                continue

            items.append(cons)
            assocs.append(
                SignalAssociation(
                    module_name="D2_consistency",
                    signal_type="consistency_status",
                    claim_id=claim_id,
                    evidence_id=getattr(cons, "evidence_id", None),
                    source_id=getattr(cons, "metadata", {}).get("source_id") if isinstance(getattr(cons, "metadata", None), Mapping) else None,
                )
            )

        if not items and bundle.consistency_results is not None:
            missing["D2_consistency"] = MissingSignalReason.NO_EVIDENCE.value

        return items, assocs, missing, warns

    def _process_temporal(
        self, bundle: VerificationSignalBundle, claim_id: str
    ) -> tuple[list[TemporalValidationResult], list[SignalAssociation], dict[str, str], list[str]]:
        """Validate and isolate D3 temporal validation results."""
        items: list[TemporalValidationResult] = []
        assocs: list[SignalAssociation] = []
        missing: dict[str, str] = {}
        warns: list[str] = []

        if bundle.temporal_results is None:
            missing["D3_temporal"] = MissingSignalReason.NOT_PROVIDED.value
            return items, assocs, missing, warns

        for temp in bundle.temporal_results:
            temp_cid = getattr(temp, "metadata", {}).get("claim_id") if isinstance(getattr(temp, "metadata", None), Mapping) else None
            if temp_cid and temp_cid != claim_id:
                msg = f"Claim ID mismatch in D3 Temporal result: expected '{claim_id}', found '{temp_cid}'."
                if self.config.strict_claim_isolation:
                    raise MismatchedClaimError(msg)
                warns.append(msg)
                continue

            items.append(temp)
            assocs.append(
                SignalAssociation(
                    module_name="D3_temporal",
                    signal_type="temporal_status",
                    claim_id=claim_id,
                    evidence_id=getattr(temp, "metadata", {}).get("evidence_id") if isinstance(getattr(temp, "metadata", None), Mapping) else None,
                    source_id=getattr(temp, "source_id", None),
                )
            )

        if not items and bundle.temporal_results is not None:
            missing["D3_temporal"] = MissingSignalReason.NO_EVIDENCE.value

        return items, assocs, missing, warns

    def _process_contradiction(
        self, bundle: VerificationSignalBundle, claim_id: str
    ) -> tuple[Optional[ContradictionAnalysisResult], list[SignalAssociation], dict[str, str], list[str]]:
        """Validate and isolate D4 contradiction analysis results."""
        assocs: list[SignalAssociation] = []
        missing: dict[str, str] = {}
        warns: list[str] = []

        res = bundle.contradiction_result
        if res is None:
            missing["D4_contradiction"] = MissingSignalReason.NOT_PROVIDED.value
            return None, assocs, missing, warns

        contra_cid = getattr(res, "claim_id", None)
        if contra_cid and contra_cid != claim_id:
            msg = f"Claim ID mismatch in D4 Contradiction result: expected '{claim_id}', found '{contra_cid}'."
            if self.config.strict_claim_isolation:
                raise MismatchedClaimError(msg)
            warns.append(msg)
            return None, assocs, missing, warns

        assocs.append(
            SignalAssociation(
                module_name="D4_contradiction",
                signal_type="conflict_summary",
                claim_id=claim_id,
            )
        )
        return res, assocs, missing, warns

    def _process_reliability(
        self, bundle: VerificationSignalBundle, claim_id: str
    ) -> tuple[list[SourceReliabilityResult], list[SignalAssociation], dict[str, str], list[str]]:
        """Validate and isolate D5 source reliability results."""
        items: list[SourceReliabilityResult] = []
        assocs: list[SignalAssociation] = []
        missing: dict[str, str] = {}
        warns: list[str] = []

        if bundle.source_reliability_results is None:
            missing["D5_reliability"] = MissingSignalReason.NOT_PROVIDED.value
            return items, assocs, missing, warns

        for rel in bundle.source_reliability_results:
            items.append(rel)
            assocs.append(
                SignalAssociation(
                    module_name="D5_reliability",
                    signal_type="reliability_rating",
                    claim_id=claim_id,
                    source_id=getattr(rel, "source_id", None),
                )
            )

        if not items and bundle.source_reliability_results is not None:
            missing["D5_reliability"] = MissingSignalReason.NO_EVIDENCE.value

        return items, assocs, missing, warns

    def _process_provenance(
        self, bundle: VerificationSignalBundle, claim_id: str
    ) -> tuple[list[ProvenanceValidationResult], list[SignalAssociation], dict[str, str], list[str]]:
        """Validate and isolate D6 provenance and freshness results."""
        items: list[ProvenanceValidationResult] = []
        assocs: list[SignalAssociation] = []
        missing: dict[str, str] = {}
        warns: list[str] = []

        if bundle.provenance_results is None:
            missing["D6_provenance"] = MissingSignalReason.NOT_PROVIDED.value
            return items, assocs, missing, warns

        for prov in bundle.provenance_results:
            items.append(prov)
            assocs.append(
                SignalAssociation(
                    module_name="D6_provenance",
                    signal_type="provenance_audit",
                    claim_id=claim_id,
                    evidence_id=getattr(prov, "evidence_id", None),
                    chunk_id=getattr(prov, "chunk_id", None),
                    source_id=getattr(prov, "source_id", None),
                )
            )

        if not items and bundle.provenance_results is not None:
            missing["D6_provenance"] = MissingSignalReason.NO_EVIDENCE.value

        return items, assocs, missing, warns

    # ── Disagreement Detection ────────────────────────────────────────────────

    def _detect_disagreements(
        self,
        claim_id: str,
        evidence_items: list[Any],
        nli_results: list[NLIResult],
        consistency_results: list[ConsistencyResult],
        temporal_results: list[TemporalValidationResult],
        contradiction_result: Optional[ContradictionAnalysisResult],
        reliability_results: list[SourceReliabilityResult],
        provenance_results: list[ProvenanceValidationResult],
    ) -> list[SignalDisagreement]:
        """Detect and structure meaningful divergences between independent verification modules."""
        disagreements: list[SignalDisagreement] = []

        ev_map = {getattr(e, "evidence_id", ""): e for e in evidence_items if getattr(e, "evidence_id", "")}
        nli_map = {getattr(n, "evidence_id", ""): n for n in nli_results if getattr(n, "evidence_id", "")}
        cons_map = {getattr(c, "evidence_id", ""): c for c in consistency_results if getattr(c, "evidence_id", "")}
        temp_map = {getattr(t, "source_id", ""): t for t in temporal_results if getattr(t, "source_id", "")}
        prov_map = {getattr(p, "source_id", ""): p for p in provenance_results if getattr(p, "source_id", "")}

        # 1. C4 vs D1 Disagreements (evaluated per evidence item)
        for ev_id, ev in ev_map.items():
            if ev_id in nli_map:
                nli = nli_map[ev_id]
                rel = getattr(ev, "relationship", None)
                if isinstance(rel, str):
                    try:
                        rel = MatchRelationship(rel.upper())
                    except ValueError:
                        pass

                nli_lbl = getattr(nli, "predicted_label", None) or getattr(nli, "label", None)
                nli_score = (
                    getattr(nli, "confidence", None)
                    or getattr(nli, "score", None)
                    or getattr(nli, "contradiction_score", None)
                    or getattr(nli, "entailment_score", None)
                    or 0.0
                )
                lbl_str = (nli_lbl.value if hasattr(nli_lbl, "value") else str(nli_lbl)).upper()

                # SUPPORTS vs CONTRADICTION
                if rel == MatchRelationship.SUPPORTS and lbl_str == "CONTRADICTION":
                    disagreements.append(
                        SignalDisagreement(
                            disagreement_type=DisagreementType.C4_VS_D1_CONTRADICTION,
                            severity=DisagreementSeverity.HIGH,
                            involved_modules=["C4_matcher", "D1_nli"],
                            evidence_id=ev_id,
                            source_id=getattr(ev, "source_id", None),
                            original_signals={
                                "c4_relationship": rel.value,
                                "d1_label": lbl_str,
                                "d1_score": nli_score,
                            },
                            explanation=(
                                f"Evidence '{ev_id}' is semantically categorized as SUPPORTS by C4, "
                                f"but D1 NLI predicts CONTRADICTION with score {nli_score:.2f}."
                            ),
                        )
                    )
                # CONTRADICTS vs ENTAILMENT
                elif rel == MatchRelationship.CONTRADICTS and lbl_str == "ENTAILMENT":
                    disagreements.append(
                        SignalDisagreement(
                            disagreement_type=DisagreementType.C4_VS_D1_CONTRADICTION,
                            severity=DisagreementSeverity.HIGH,
                            involved_modules=["C4_matcher", "D1_nli"],
                            evidence_id=ev_id,
                            source_id=getattr(ev, "source_id", None),
                            original_signals={
                                "c4_relationship": rel.value,
                                "d1_label": lbl_str,
                                "d1_score": nli_score,
                            },
                            explanation=(
                                f"Evidence '{ev_id}' is semantically categorized as CONTRADICTS by C4, "
                                f"but D1 NLI predicts ENTAILMENT with score {nli_score:.2f}."
                            ),
                        )
                    )

        # 2. C4 vs D2 Disagreements
        for ev_id, ev in ev_map.items():
            if ev_id in cons_map:
                cons = cons_map[ev_id]
                rel = getattr(ev, "relationship", None)
                overall_status = getattr(cons, "overall_status", None)
                mismatched_count = getattr(cons, "mismatched_count", 0)
                matched_count = getattr(cons, "matched_count", 0)

                status_str = (overall_status.value if hasattr(overall_status, "value") else str(overall_status)).upper()
                is_mismatch = (status_str in ("MISMATCH", "INCONSISTENT") or mismatched_count > 0)
                is_match = (status_str in ("MATCH", "CONSISTENT") or (matched_count > 0 and mismatched_count == 0))

                if rel == MatchRelationship.SUPPORTS and is_mismatch:
                    disagreements.append(
                        SignalDisagreement(
                            disagreement_type=DisagreementType.C4_VS_D2_NUMERICAL_MISMATCH,
                            severity=DisagreementSeverity.HIGH,
                            involved_modules=["C4_matcher", "D2_consistency"],
                            evidence_id=ev_id,
                            source_id=getattr(ev, "source_id", None),
                            original_signals={
                                "c4_relationship": rel.value if hasattr(rel, "value") else str(rel),
                                "d2_overall_status": status_str,
                            },
                            explanation=(
                                f"Evidence '{ev_id}' is marked as SUPPORTS by C4, but D2 numerical "
                                "consistency detected a factual MISMATCH (numerical or entity discrepancy)."
                            ),
                        )
                    )
                elif rel == MatchRelationship.CONTRADICTS and is_match:
                    disagreements.append(
                        SignalDisagreement(
                            disagreement_type=DisagreementType.C4_VS_D2_MATCHING_FACTS,
                            severity=DisagreementSeverity.MEDIUM,
                            involved_modules=["C4_matcher", "D2_consistency"],
                            evidence_id=ev_id,
                            source_id=getattr(ev, "source_id", None),
                            original_signals={
                                "c4_relationship": rel.value if hasattr(rel, "value") else str(rel),
                                "d2_overall_status": status_str,
                            },
                            explanation=(
                                f"Evidence '{ev_id}' is marked as CONTRADICTS by C4, but D2 consistency "
                                "extracted matching numerical or entity facts."
                            ),
                        )
                    )

        # 3. D3 Temporal Discrepancies
        for ev in evidence_items:
            sid = getattr(ev, "source_id", "")
            rel = getattr(ev, "relationship", None)
            if sid and sid in temp_map:
                temp = temp_map[sid]
                t_status = getattr(temp, "temporal_status", None) or getattr(temp, "status", None)
                status_str = (t_status.value if hasattr(t_status, "value") else str(t_status)).upper()
                superseded_by = getattr(temp, "superseded_by", None) or getattr(temp, "supersedes_source_id", None)

                if status_str == "SUPERSEDED" and rel == MatchRelationship.SUPPORTS:
                    disagreements.append(
                        SignalDisagreement(
                            disagreement_type=DisagreementType.TEMPORAL_SUPERSEDED_EVIDENCE,
                            severity=DisagreementSeverity.HIGH,
                            involved_modules=["C4_matcher", "D3_temporal"],
                            evidence_id=getattr(ev, "evidence_id", None),
                            source_id=sid,
                            original_signals={
                                "c4_relationship": rel.value if hasattr(rel, "value") else str(rel),
                                "d3_status": status_str,
                                "superseded_by": superseded_by,
                            },
                            explanation=(
                                f"Source '{sid}' supports the claim proposition, but D3 temporal validation "
                                f"confirms this policy document was SUPERSEDED (replaced by '{superseded_by}')."
                            ),
                        )
                    )

        # 4. D4 Unresolved Conflicts Diagnostic Preservation
        has_contra = (
            contradiction_result is not None
            and (
                getattr(contradiction_result, "has_conflicts", False)
                or getattr(contradiction_result, "conflict_count", 0) > 0
                or len(getattr(contradiction_result, "conflicts", [])) > 0
            )
        )
        if has_contra:
            for conflict in contradiction_result.conflicts:
                sev = getattr(conflict, "severity", None)
                sev_str = (sev.value if hasattr(sev, "value") else str(sev)).upper()
                if sev_str == "HIGH":
                    desc = getattr(conflict, "description", None) or (
                        ", ".join(conflict.descriptions) if getattr(conflict, "descriptions", None) else ""
                    )
                    ctype = getattr(conflict, "conflict_type", "")
                    ctype_str = ctype.value if hasattr(ctype, "value") else str(ctype)
                    disagreements.append(
                        SignalDisagreement(
                            disagreement_type=DisagreementType.UNRESOLVED_CROSS_EVIDENCE_CONFLICT,
                            severity=DisagreementSeverity.HIGH,
                            involved_modules=["D4_contradiction"],
                            evidence_id=conflict.evidence_ids[0] if getattr(conflict, "evidence_ids", None) else None,
                            source_id=None,
                            original_signals={
                                "conflict_type": ctype_str,
                                "severity": sev_str,
                                "involved_evidence_ids": list(getattr(conflict, "evidence_ids", [])),
                            },
                            explanation=f"D4 detected a high-severity cross-evidence conflict: {desc}",
                        )
                    )

        # 5. D5 vs D6 Reliability and Provenance Conflicts
        for rel in reliability_results:
            sid = getattr(rel, "source_id", "")
            if sid and sid in prov_map:
                prov = prov_map[sid]
                # High reliability with Broken traceability
                if (
                    rel.reliability_label == ReliabilityLabel.HIGH.value
                    and prov.traceability_status == TraceabilityStatus.BROKEN
                ):
                    disagreements.append(
                        SignalDisagreement(
                            disagreement_type=DisagreementType.RELIABLE_SOURCE_BROKEN_PROVENANCE,
                            severity=DisagreementSeverity.HIGH,
                            involved_modules=["D5_reliability", "D6_provenance"],
                            evidence_id=prov.evidence_id,
                            source_id=sid,
                            original_signals={
                                "d5_reliability_label": rel.reliability_label,
                                "d6_traceability_status": prov.traceability_status.value,
                            },
                            explanation=(
                                f"Source '{sid}' holds HIGH institutional authority and reliability rating, "
                                f"but D6 provenance audit detected BROKEN evidence traceability."
                            ),
                        )
                    )
                # High reliability with Fingerprint Mismatch (tampered or modified document bytes)
                if (
                    rel.reliability_label == ReliabilityLabel.HIGH.value
                    and prov.document_integrity_status == DocumentIntegrityStatus.MISMATCH
                ):
                    disagreements.append(
                        SignalDisagreement(
                            disagreement_type=DisagreementType.RELIABLE_SOURCE_FINGERPRINT_MISMATCH,
                            severity=DisagreementSeverity.HIGH,
                            involved_modules=["D5_reliability", "D6_provenance"],
                            evidence_id=prov.evidence_id,
                            source_id=sid,
                            original_signals={
                                "d5_reliability_label": rel.reliability_label,
                                "d6_integrity_status": prov.document_integrity_status.value,
                            },
                            explanation=(
                                f"Source '{sid}' has HIGH authority score, but D6 document integrity "
                                "detected a SHA-256 fingerprint MISMATCH (local document modified since ingestion)."
                            ),
                        )
                    )

        return disagreements

    def _build_synthesis_explanation(
        self,
        claim_id: str,
        claim_text: str,
        grouped: dict[MatchRelationship, list[Any]],
        nli_results: list[NLIResult],
        consistency_results: list[ConsistencyResult],
        temporal_results: list[TemporalValidationResult],
        contradiction_result: Optional[ContradictionAnalysisResult],
        reliability_results: list[SourceReliabilityResult],
        provenance_results: list[ProvenanceValidationResult],
        disagreements: list[SignalDisagreement],
        missing_signals: dict[str, str],
    ) -> str:
        """Construct neutral, multi-perspective narrative explaining the evidence landscape."""
        n_supp = len(grouped[MatchRelationship.SUPPORTS])
        n_contra = len(grouped[MatchRelationship.CONTRADICTS])
        n_part = len(grouped[MatchRelationship.PARTIALLY_SUPPORTS])

        # Semantic summary
        ev_summary = f"{n_supp} supporting, {n_contra} contradicting, and {n_part} partially supporting passage(s)"

        # Numerical consistency summary
        num_mismatches = sum(
            1 for c in consistency_results if getattr(c, "overall_status", None) == ComparisonStatus.MISMATCH
        )
        num_summary = f"{num_mismatches} numerical mismatch(es)" if consistency_results else "numerical checks not performed"

        # Temporal summary
        stale_or_superseded = sum(
            1
            for t in temporal_results
            if (
                getattr(t, "temporal_status", None) == TemporalStatus.SUPERSEDED
                or getattr(t, "status", None) == TemporalStatus.SUPERSEDED
            )
        )
        temp_summary = f"{stale_or_superseded} superseded source(s)" if temporal_results else "temporal validity not evaluated"

        # Cross-evidence conflicts
        contra_count = (
            len(contradiction_result.conflicts)
            if contradiction_result and getattr(contradiction_result, "conflicts", None)
            else 0
        )
        contra_summary = f"{contra_count} cross-evidence conflict(s)"

        # Missing signals
        missing_str = ", ".join(f"{k} ({v})" for k, v in missing_signals.items()) if missing_signals else "none"

        disagreements_summary = f"{len(disagreements)} signal disagreement(s) identified"

        return (
            f"Evidence synthesis for claim '{claim_id}': Retained {ev_summary}. "
            f"Fact consistency: {num_summary}. Temporal status: {temp_summary}. "
            f"Cross-evidence conflicts: {contra_summary}. Disagreements: {disagreements_summary}. "
            f"Missing signals: {missing_str}. "
            "Note: Synthesis aggregates independent diagnostic signals without computing a final verdict "
            "or asserting that majority signal alignment guarantees factual truth."
        )


# ── Process Singleton & Convenience Functions ─────────────────────────────────

_AGGREGATOR_SINGLETON: Optional[SignalAggregator] = None


def get_signal_aggregator(config: Optional[SignalAggregatorConfig] = None) -> SignalAggregator:
    """Retrieve or initialize the process-level SignalAggregator singleton."""
    global _AGGREGATOR_SINGLETON
    if _AGGREGATOR_SINGLETON is None or config is not None:
        _AGGREGATOR_SINGLETON = SignalAggregator(config=config)
    return _AGGREGATOR_SINGLETON


def aggregate_claim_signals(
    bundle: VerificationSignalBundle,
    *,
    config: Optional[SignalAggregatorConfig] = None,
) -> ClaimEvidenceSynthesis:
    """
    Aggregate and synthesize verification signals for a single claim.

    Parameters
    ----------
    bundle : Populated or partially populated VerificationSignalBundle.
    config : Optional custom SignalAggregatorConfig.

    Returns
    -------
    ClaimEvidenceSynthesis : Structured multi-dimensional claim synthesis.
    """
    aggregator = get_signal_aggregator(config) if config is None else SignalAggregator(config)
    return aggregator.aggregate(bundle)


def aggregate_claim_signals_batch(
    bundles: Sequence[VerificationSignalBundle],
    *,
    config: Optional[SignalAggregatorConfig] = None,
) -> list[ClaimEvidenceSynthesis]:
    """
    Aggregate and synthesize verification signals for multiple claims in batch, preserving order.

    Parameters
    ----------
    bundles : Sequence of VerificationSignalBundle objects.
    config  : Optional custom SignalAggregatorConfig.

    Returns
    -------
    list[ClaimEvidenceSynthesis] : Syntheses in identical sequence.
    """
    aggregator = get_signal_aggregator(config) if config is None else SignalAggregator(config)
    return aggregator.aggregate_batch(bundles)
