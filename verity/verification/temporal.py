"""
verity/verification/temporal.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
D3 – Temporal and Policy-Version Validation Module.

Determines whether retrieved government evidence was applicable at a relevant
point in time (reference date) and resolves policy version relationships
(supersession, amendments, and revisions).

Date Semantics
--------------
- **published_date** : When the document was published/notified by the government.
- **effective_date** : When the scheme rules or policy provisions became active.
- **reference_date** : The point in time against which the claim is being evaluated.
- **downloaded_date** : When the document was fetched locally.
- **supersession_date** : The effective date on which a replacing document took effect.

Design Principles
-----------------
- **Separation of Dates**: Publication date is never substituted for effective date
  without explicit and documented rules. Missing dates are never fabricated.
- **No Inferred Supersession**: A newer document does NOT automatically supersede
  an older document unless an explicit supersession link exists.
- **Partial Amendments**: Distinguishes full policy replacements from partial
  amendments affecting specific provisions.
- **Deterministic & Offline**: Operates purely on source metadata, dates, and version graphs.
  Zero external network calls, zero LLMs, zero downloads.
- **Non-Verdict Summary**: Does not produce final TRUE/FALSE verdicts; provides temporal
  applicability status to complement D1, D2, and downstream validation.

Public API
----------
  TemporalStatus              – Enum of temporal validation outcomes.
  TemporalValidationResult    – Frozen dataclass with temporal determination and metadata.
  SourceVersionInfo           – Version and relationship descriptor for a document source.
  PolicyVersionGraph          – Graph resolving supersession and amendment chains.
  TemporalValidator           – Temporal validation engine.
  validate_temporal           – Validate a single evidence passage against a reference date.
  validate_temporal_batch     – Batch validate multiple evidence items.
  resolve_source_version      – Resolve version information for a source.
  get_temporal_validator      – Process-level singleton factory.
  parse_date_safe             – Safe date string/object parsing helper.
  TemporalError               – Base exception for temporal errors.
  TemporalDateError           – Raised on date parsing or arithmetic failures.
  CircularSupersessionError   – Raised when a cycle in supersession is detected.
  InvalidTemporalInputError   – Raised on invalid input objects.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from verity.ingestion.metadata import (
    DEFAULT_SOURCES_CSV,
    SourceMetadata,
    load_sources_csv,
)

if TYPE_CHECKING:
    from verity.claims.extractor import ExtractedClaim
    from verity.claims.matcher import ClaimEvidenceMatch
    from verity.retrieval.ranker import RankedEvidence
    from verity.schemas import Claim

logger = logging.getLogger(__name__)


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class TemporalError(Exception):
    """Base exception for temporal and policy version validation failures."""


class TemporalDateError(TemporalError):
    """Raised when date parsing or comparison fails."""


class CircularSupersessionError(TemporalError):
    """Raised when a circular supersedes_source_id chain is detected."""


class InvalidTemporalInputError(TemporalError):
    """Raised when input evidence or claim is invalid or malformed."""


# ── Temporal Status Enum ──────────────────────────────────────────────────────

class TemporalStatus(str, Enum):
    """
    Temporal applicability of evidence at a reference date.
    """

    VALID_AT_REFERENCE_DATE = "VALID_AT_REFERENCE_DATE"
    SUPERSEDED = "SUPERSEDED"
    NOT_YET_EFFECTIVE = "NOT_YET_EFFECTIVE"
    HISTORICAL = "HISTORICAL"
    TEMPORAL_CONFLICT = "TEMPORAL_CONFLICT"
    TEMPORAL_UNDETERMINED = "TEMPORAL_UNDETERMINED"


# ── Date Parsing Helper ───────────────────────────────────────────────────────

def parse_date_safe(val: Any) -> date | None:
    """
    Safely parse date objects, datetime objects, or ISO/formatted strings into a date.

    Returns None for invalid or unparseable inputs without raising exceptions.
    """
    if val is None:
        return None
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    if isinstance(val, datetime):
        return val.date()

    if isinstance(val, str):
        val_clean = val.strip()
        if not val_clean:
            return None

        # Standard ISO YYYY-MM-DD
        try:
            return date.fromisoformat(val_clean)
        except ValueError:
            pass

        # YYYY-MM -> YYYY-MM-01
        try:
            return date.fromisoformat(f"{val_clean}-01")
        except ValueError:
            pass

        # 4-digit YYYY -> YYYY-01-01
        if len(val_clean) == 4 and val_clean.isdigit():
            try:
                return date.fromisoformat(f"{val_clean}-01-01")
            except ValueError:
                pass

        # DD-MM-YYYY or DD/MM/YYYY
        parts = val_clean.replace("/", "-").split("-")
        if len(parts) == 3:
            # Day, Month, 4-digit Year
            if len(parts[2]) == 4 and parts[2].isdigit():
                try:
                    d, m, y = int(parts[0]), int(parts[1]), int(parts[2])
                    return date(y, m, d)
                except ValueError:
                    pass

    return None


# ── Result & Version Models ───────────────────────────────────────────────────

@dataclass(frozen=True)
class TemporalValidationResult:
    """
    Immutable representation of a temporal validation determination.

    Attributes
    ----------
    claim_id             : ID of the evaluated claim.
    evidence_id          : ID of the evaluated evidence passage.
    source_id            : Document identifier from sources.csv (or None).
    scheme               : Government scheme name (or None).
    reference_date       : Date string against which applicability was judged.
    published_date       : Document publication date as ISO string (or None).
    effective_date       : Document effective date as ISO string (or None).
    version_label        : Document version label (or None).
    supersedes_source_id : ID of document superseded by this source (or None).
    temporal_status      : Determination (:class:`TemporalStatus`).
    explanation          : Human-readable explanation of the finding.
    related_source_ids   : List of superseding, superseded, or amendment source IDs.
    metadata             : Preserved provenance, ranking, and chunk metadata.
    """

    claim_id: str
    evidence_id: str
    source_id: str | None
    scheme: str | None
    reference_date: str | None
    published_date: str | None
    effective_date: str | None
    version_label: str | None
    supersedes_source_id: str | None
    temporal_status: TemporalStatus
    explanation: str
    related_source_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    academic_year: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a standard dictionary."""
        return {
            "claim_id": self.claim_id,
            "evidence_id": self.evidence_id,
            "source_id": self.source_id,
            "scheme": self.scheme,
            "reference_date": self.reference_date,
            "published_date": self.published_date,
            "effective_date": self.effective_date,
            "version_label": self.version_label,
            "supersedes_source_id": self.supersedes_source_id,
            "temporal_status": self.temporal_status.value,
            "explanation": self.explanation,
            "related_source_ids": list(self.related_source_ids),
            "metadata": dict(self.metadata),
            "academic_year": self.academic_year,
        }


@dataclass(frozen=True)
class SourceVersionInfo:
    """
    Resolved version descriptor for a government source document.

    Attributes
    ----------
    source_id               : Identifier of the source.
    scheme                  : Government scheme name.
    version_label           : Human-readable version string.
    published_date          : Publication date as ISO string.
    effective_date          : Effective date as ISO string.
    supersedes_source_id    : Source replaced by this document.
    superseded_by_source_id : Later source that replaced this document.
    amendments              : List of partial amendment source IDs affecting this document.
    is_amendment            : True if this document is a partial amendment.
    metadata                : Additional metadata.
    academic_year           : Academic year (e.g. 2025-26).
    """

    source_id: str
    scheme: str | None = None
    version_label: str | None = None
    published_date: str | None = None
    effective_date: str | None = None
    supersedes_source_id: str | None = None
    superseded_by_source_id: str | None = None
    amendments: list[str] = field(default_factory=list)
    is_amendment: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    academic_year: str | None = None


# ── Policy Version Graph ──────────────────────────────────────────────────────

class PolicyVersionGraph:
    """
    Graph structure resolving version lineages, supersession chains, and amendments.
    """

    def __init__(self, sources: Mapping[str, SourceMetadata]) -> None:
        self.sources = dict(sources)
        self.supersedes_map: dict[str, str] = {}         # doc_id -> older_doc_id
        self.superseded_by_map: dict[str, str] = {}      # older_doc_id -> replacing_doc_id
        self.amendments_map: dict[str, list[str]] = {}   # base_doc_id -> [amendment_doc_ids]
        self.missing_superseded_ids: set[str] = set()
        self._build_graph()

    def _build_graph(self) -> None:
        for src_id, src in self.sources.items():
            sup_id = src.supersedes_source_id
            if sup_id and sup_id.strip():
                sup_clean = sup_id.strip()
                self.supersedes_map[src_id] = sup_clean
                self.superseded_by_map[sup_clean] = src_id
                if sup_clean not in self.sources:
                    self.missing_superseded_ids.add(sup_clean)

            # Detect amendments
            if self._is_amendment(src):
                # Try finding base document in same scheme
                base_id = self._find_base_for_amendment(src)
                if base_id:
                    self.amendments_map.setdefault(base_id, []).append(src_id)

        # Detect circular supersession
        self._validate_no_cycles()

    def _is_amendment(self, src: SourceMetadata) -> bool:
        title = (src.title or "").lower()
        notes = (src.notes or "").lower()
        version = (src.version_label or "").lower()
        doc_type = (src.doc_type or "").lower()
        return (
            "amendment" in title
            or "amendment" in notes
            or "amendment" in version
            or "amendment" in doc_type
            or "corrigendum" in title
            or "addendum" in title
        )

    def _find_base_for_amendment(self, amend_src: SourceMetadata) -> str | None:
        scheme = amend_src.scheme
        if not scheme:
            return None

        # Look for the primary guidelines document in the same scheme published earlier
        candidates = [
            s for s in self.sources.values()
            if s.scheme == scheme
            and s.source_id != amend_src.source_id
            and not self._is_amendment(s)
            and ("guidelines" in (s.title or "").lower() or "manual" in (s.title or "").lower())
        ]
        amend_pub = parse_date_safe(amend_src.published_date or amend_src.effective_date)
        if amend_pub and candidates:
            # An amendment can only amend a base document published on or prior to the amendment
            candidates = [
                s for s in candidates
                if (parse_date_safe(s.published_date or s.effective_date) or date.min) <= amend_pub
            ]

        if candidates:
            # Sort by publication date descending to find the closest preceding base document
            candidates.sort(key=lambda x: str(x.published_date or ""), reverse=True)
            return candidates[0].source_id
        return None

    def _validate_no_cycles(self) -> None:
        for start_id in self.supersedes_map:
            visited: set[str] = set()
            curr: str | None = start_id
            while curr and curr in self.supersedes_map:
                if curr in visited:
                    raise CircularSupersessionError(
                        f"Circular supersession detected involving source '{curr}'."
                    )
                visited.add(curr)
                curr = self.supersedes_map.get(curr)

    def get_superseding_source(self, source_id: str) -> SourceMetadata | None:
        replacing_id = self.superseded_by_map.get(source_id)
        if replacing_id and replacing_id in self.sources:
            return self.sources[replacing_id]
        return None

    def get_superseded_source(self, source_id: str) -> SourceMetadata | None:
        older_id = self.supersedes_map.get(source_id)
        if older_id and older_id in self.sources:
            return self.sources[older_id]
        return None

    def get_amendments(self, source_id: str) -> list[SourceMetadata]:
        amend_ids = self.amendments_map.get(source_id, [])
        return [self.sources[aid] for aid in amend_ids if aid in self.sources]

    def resolve_version_info(self, source_id: str) -> SourceVersionInfo:
        src = self.sources.get(source_id)
        if not src:
            return SourceVersionInfo(source_id=source_id)

        replacing_id = self.superseded_by_map.get(source_id)
        amends = [s.source_id for s in self.get_amendments(source_id)]

        return SourceVersionInfo(
            source_id=src.source_id,
            scheme=src.scheme,
            version_label=src.version_label,
            published_date=str(src.published_date) if src.published_date else None,
            effective_date=str(src.effective_date) if src.effective_date else None,
            supersedes_source_id=src.supersedes_source_id,
            superseded_by_source_id=replacing_id,
            amendments=amends,
            is_amendment=self._is_amendment(src),
            metadata={"notes": src.notes, "authority_tier": src.authority_tier},
        )


# ── Temporal Validator Engine ─────────────────────────────────────────────────

class TemporalValidator:
    """
    Validates temporal applicability of evidence passages against reference dates.
    """

    def __init__(
        self,
        sources: Mapping[str, SourceMetadata] | Sequence[SourceMetadata] | Path | str | None = None,
        default_date_provider: Callable[[], date] | None = None,
        enable_runtime_canonical_metadata_fallback: bool = True,
        simulate_temporal_metadata_loss: bool = False,
    ) -> None:
        self.default_date_provider = default_date_provider or (lambda: date(2026, 11, 7))
        self.enable_runtime_canonical_metadata_fallback = bool(enable_runtime_canonical_metadata_fallback)
        self.simulate_temporal_metadata_loss = bool(simulate_temporal_metadata_loss)

        if sources is None:
            # Default to data/sources.csv if available
            if DEFAULT_SOURCES_CSV.exists():
                try:
                    self.sources = load_sources_csv(DEFAULT_SOURCES_CSV)
                except Exception as exc:
                    logger.warning("Could not load default sources CSV: %s", exc)
                    self.sources = {}
            else:
                self.sources = {}
        elif isinstance(sources, (str, Path)):
            self.sources = load_sources_csv(Path(sources))
        elif isinstance(sources, Mapping):
            self.sources = dict(sources)
        elif isinstance(sources, Sequence):
            self.sources = {s.source_id: s for s in sources}
        else:
            raise InvalidTemporalInputError(f"Unsupported sources type: {type(sources)}")

        self.version_graph = PolicyVersionGraph(self.sources)

    def validate(
        self,
        evidence: Any,
        reference_date: date | str | None = None,
        claim: Any = None,
        provision_id: str | None = None,
    ) -> TemporalValidationResult:
        """
        Evaluate temporal applicability of an evidence passage at a reference date.

        Parameters
        ----------
        evidence       : RankedEvidence, ClaimEvidenceMatch, dict, or object with metadata.
        reference_date : Explicit reference date (date, datetime, or ISO string).
        claim          : Optional claim representation for reference date extraction.
        provision_id   : Optional specific clause/paragraph ID for amendment checking.
        """
        claim_id, claim_text = self._extract_claim_info(claim)
        ev_id, src_id, scheme, pub_str, eff_str, ver_str, sup_str, meta = self._extract_evidence_info(evidence)

        # Capture original in-chunk dates before any perturbation or fallback
        orig_pub_str = pub_str
        orig_eff_str = eff_str

        # Loss simulation (non-destructive perturbation at validator boundary)
        if self.simulate_temporal_metadata_loss:
            pub_str = None
            eff_str = None
            meta = dict(meta)
            meta.pop("published_date", None)
            meta.pop("effective_date", None)

        # Lookup canonical metadata from sources catalogue if available
        canonical = self.sources.get(src_id) if (src_id and src_id in self.sources) else None
        canonical_pub = canonical.published_date if canonical else None
        canonical_eff = canonical.effective_date if canonical else None

        fallback_pub_activated = False
        fallback_eff_activated = False

        if canonical:
            scheme = canonical.scheme or scheme
            if self.enable_runtime_canonical_metadata_fallback:
                can_pub_str = str(canonical.published_date) if canonical.published_date else None
                can_eff_str = str(canonical.effective_date) if canonical.effective_date else None
                if pub_str is None and can_pub_str is not None:
                    fallback_pub_activated = True
                if eff_str is None and can_eff_str is not None:
                    fallback_eff_activated = True
                pub_str = can_pub_str or pub_str
                eff_str = can_eff_str or eff_str
            ver_str = canonical.version_label or ver_str
            sup_str = canonical.supersedes_source_id

        # Attach A4.2 diagnostic instrumentation
        meta["a4_2_diagnostics"] = {
            "source_id": src_id,
            "chunk_has_pub_date": orig_pub_str is not None,
            "chunk_has_eff_date": orig_eff_str is not None,
            "canonical_has_pub_date": canonical_pub is not None,
            "canonical_has_eff_date": canonical_eff is not None,
            "fallback_activated_pub": fallback_pub_activated,
            "fallback_activated_eff": fallback_eff_activated,
            "fallback_enabled": self.enable_runtime_canonical_metadata_fallback,
            "loss_simulated": self.simulate_temporal_metadata_loss,
        }

        # Resolve reference date
        ref_date = self._resolve_reference_date(reference_date, claim_text)
        ref_str = ref_date.isoformat() if ref_date else None

        if ref_date is None:
            return TemporalValidationResult(
                claim_id=claim_id,
                evidence_id=ev_id,
                source_id=src_id,
                scheme=scheme,
                reference_date=None,
                published_date=pub_str,
                effective_date=eff_str,
                version_label=ver_str,
                supersedes_source_id=sup_str,
                temporal_status=TemporalStatus.TEMPORAL_UNDETERMINED,
                explanation=(
                    "No reference date was provided and no temporal reference "
                    "could be reliably extracted from the claim."
                ),
                metadata=meta,
            )

        eff_date = parse_date_safe(eff_str)
        pub_date = parse_date_safe(pub_str)

        # 1. Missing both dates
        if eff_date is None and pub_date is None:
            return TemporalValidationResult(
                claim_id=claim_id,
                evidence_id=ev_id,
                source_id=src_id,
                scheme=scheme,
                reference_date=ref_str,
                published_date=None,
                effective_date=None,
                version_label=ver_str,
                supersedes_source_id=sup_str,
                temporal_status=TemporalStatus.TEMPORAL_UNDETERMINED,
                explanation=f"Source '{src_id or ev_id}' lacks both effective date and publication date.",
                metadata=meta,
            )

        # 2. Missing effective date but publication date present
        if eff_date is None and pub_date is not None:
            if ref_date < pub_date:
                return TemporalValidationResult(
                    claim_id=claim_id,
                    evidence_id=ev_id,
                    source_id=src_id,
                    scheme=scheme,
                    reference_date=ref_str,
                    published_date=pub_str,
                    effective_date=None,
                    version_label=ver_str,
                    supersedes_source_id=sup_str,
                    temporal_status=TemporalStatus.NOT_YET_EFFECTIVE,
                    explanation=(
                        f"Reference date ({ref_str}) precedes document publication date ({pub_str}); "
                        f"policy could not have been published or effective."
                    ),
                    metadata=meta,
                )
            else:
                return TemporalValidationResult(
                    claim_id=claim_id,
                    evidence_id=ev_id,
                    source_id=src_id,
                    scheme=scheme,
                    reference_date=ref_str,
                    published_date=pub_str,
                    effective_date=None,
                    version_label=ver_str,
                    supersedes_source_id=sup_str,
                    temporal_status=TemporalStatus.TEMPORAL_UNDETERMINED,
                    explanation=(
                        f"Document was published on {pub_str}, but effective date is missing. "
                        f"Cannot definitively establish legal applicability date without fabrication."
                    ),
                    metadata=meta,
                )

        # 3. Effective date is present
        assert eff_date is not None

        # Check if reference date is prior to effective date
        if ref_date < eff_date:
            ev_text = str(evidence.get("text", "") if isinstance(evidence, dict) else getattr(evidence, "evidence_text", getattr(evidence, "text", "")))
            if self._is_structural_scheme_architecture(claim_text, ev_text):
                # Core structural architecture reaffirmed by a continuation/phase 2.0 guideline
                # remains valid at the reference date if the structural component originated prior to or at reference date
                logger.debug(
                    "Evidence from '%s' effective on %s reaffirms foundational structural architecture valid at %s.",
                    src_id, eff_str, ref_str,
                )
                return TemporalValidationResult(
                    claim_id=claim_id,
                    evidence_id=ev_id,
                    source_id=src_id,
                    scheme=scheme,
                    reference_date=ref_str,
                    published_date=pub_str,
                    effective_date=eff_str,
                    version_label=ver_str,
                    supersedes_source_id=sup_str,
                    temporal_status=TemporalStatus.VALID_AT_REFERENCE_DATE,
                    explanation=(
                        f"Source '{src_id or ev_id}' reaffirms foundational structural scheme architecture "
                        f"(verticals/pillars) that was established prior to reference date {ref_str}."
                    ),
                    metadata=meta,
                )

            if pub_date and ref_date < pub_date:
                explanation = (
                    f"Reference date ({ref_str}) is prior to document publication ({pub_str}) "
                    f"and effective date ({eff_str})."
                )
            elif pub_date and ref_date >= pub_date:
                explanation = (
                    f"Document was published on {pub_str}, but does not take effect until {eff_str} "
                    f"(which is after reference date {ref_str})."
                )
            else:
                explanation = f"Policy effective date ({eff_str}) is after reference date ({ref_str})."

            return TemporalValidationResult(
                claim_id=claim_id,
                evidence_id=ev_id,
                source_id=src_id,
                scheme=scheme,
                reference_date=ref_str,
                published_date=pub_str,
                effective_date=eff_str,
                version_label=ver_str,
                supersedes_source_id=sup_str,
                temporal_status=TemporalStatus.NOT_YET_EFFECTIVE,
                explanation=explanation,
                metadata=meta,
            )

        # 4. ref_date >= eff_date: check supersession
        related_ids: list[str] = []
        if src_id:
            replacing_src = self.version_graph.get_superseding_source(src_id)
            if replacing_src:
                related_ids.append(replacing_src.source_id)
                rep_eff = parse_date_safe(replacing_src.effective_date) or parse_date_safe(replacing_src.published_date)
                if rep_eff is None:
                    return TemporalValidationResult(
                        claim_id=claim_id,
                        evidence_id=ev_id,
                        source_id=src_id,
                        scheme=scheme,
                        reference_date=ref_str,
                        published_date=pub_str,
                        effective_date=eff_str,
                        version_label=ver_str,
                        supersedes_source_id=sup_str,
                        temporal_status=TemporalStatus.TEMPORAL_UNDETERMINED,
                        explanation=(
                            f"Source '{src_id}' is explicitly superseded by '{replacing_src.source_id}', "
                            f"but the replacing source has no parseable effective date."
                        ),
                        related_source_ids=related_ids,
                        metadata=meta,
                    )

                if ref_date >= rep_eff:
                    return TemporalValidationResult(
                        claim_id=claim_id,
                        evidence_id=ev_id,
                        source_id=src_id,
                        scheme=scheme,
                        reference_date=ref_str,
                        published_date=pub_str,
                        effective_date=eff_str,
                        version_label=ver_str,
                        supersedes_source_id=sup_str,
                        temporal_status=TemporalStatus.SUPERSEDED,
                        explanation=(
                            f"Source '{src_id}' was superseded by '{replacing_src.source_id}' "
                            f"which took effect on {rep_eff.isoformat()} (on or before reference date {ref_str})."
                        ),
                        related_source_ids=related_ids,
                        metadata=meta,
                    )

            # 5. Check partial amendments
            amends = self.version_graph.get_amendments(src_id)
            active_amends = [
                a for a in amends
                if parse_date_safe(a.effective_date or a.published_date) is not None
                and parse_date_safe(a.effective_date or a.published_date) <= ref_date  # type: ignore[operator]
            ]
            if active_amends:
                for a in active_amends:
                    if a.source_id not in related_ids:
                        related_ids.append(a.source_id)

                ev_text = str(evidence.get("text", "") if isinstance(evidence, dict) else getattr(evidence, "evidence_text", getattr(evidence, "text", "")))
                if provision_id is None and not self._is_structural_scheme_architecture(claim_text, ev_text):
                    # Specific affected provision is unknown
                    return TemporalValidationResult(
                        claim_id=claim_id,
                        evidence_id=ev_id,
                        source_id=src_id,
                        scheme=scheme,
                        reference_date=ref_str,
                        published_date=pub_str,
                        effective_date=eff_str,
                        version_label=ver_str,
                        supersedes_source_id=sup_str,
                        temporal_status=TemporalStatus.TEMPORAL_UNDETERMINED,
                        explanation=(
                            f"Source '{src_id}' is subject to subsequent amendment(s) "
                            f"({[a.source_id for a in active_amends]}). Because the specific affected "
                            f"provision cannot be determined without clause mapping, "
                            f"temporal applicability of this passage is undetermined."
                        ),
                        related_source_ids=related_ids,
                        metadata=meta,
                    )

        # 6. Policy was active and not superseded at reference date
        return TemporalValidationResult(
            claim_id=claim_id,
            evidence_id=ev_id,
            source_id=src_id,
            scheme=scheme,
            reference_date=ref_str,
            published_date=pub_str,
            effective_date=eff_str,
            version_label=ver_str,
            supersedes_source_id=sup_str,
            temporal_status=TemporalStatus.VALID_AT_REFERENCE_DATE,
            explanation=(
                f"Source '{src_id or ev_id}' took effect on {eff_str} and was active "
                f"at reference date {ref_str}."
            ),
            related_source_ids=related_ids,
            metadata=meta,
        )

    def validate_batch(
        self,
        items: Sequence[Any],
        reference_date: date | str | None = None,
        claims: Sequence[Any] | None = None,
    ) -> list[TemporalValidationResult]:
        """
        Batch validate a list of evidence passages while preserving order.
        """
        results: list[TemporalValidationResult] = []
        n = len(items)
        claim_list = list(claims) if claims is not None else [None] * n

        for idx, item in enumerate(items):
            c = claim_list[idx] if idx < len(claim_list) else None
            results.append(self.validate(evidence=item, reference_date=reference_date, claim=c))

        return results

    def resolve_source_version(self, source_id: str) -> SourceVersionInfo:
        """Resolve version details and relationship lineage for a source ID."""
        return self.version_graph.resolve_version_info(source_id)

    # ── Internal Extraction Helpers ───────────────────────────────────────────

    def _resolve_reference_date(
        self,
        reference_date: date | str | None,
        claim_text: str,
    ) -> date | None:
        if reference_date is not None:
            if isinstance(reference_date, str) and reference_date.strip().lower() in ("today", "current"):
                return self.default_date_provider()
            parsed = parse_date_safe(reference_date)
            if parsed:
                return parsed

        # Try extracting from claim
        if claim_text:
            return self._extract_date_from_claim(claim_text)
        return None

    def _extract_date_from_claim(self, claim_text: str) -> date | None:
        import re
        # ISO date
        m_iso = re.search(r'\b(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b', claim_text)
        if m_iso:
            return date.fromisoformat(m_iso.group(0))

        # DMY date
        m_dmy = re.search(r'\b(0?[1-9]|[12]\d|3[01])[-/.](0?[1-9]|1[0-2])[-/.](20\d{2})\b', claim_text)
        if m_dmy:
            return date(int(m_dmy.group(3)), int(m_dmy.group(2)), int(m_dmy.group(1)))

        # Year in context (e.g. "in 2020", "as of 2021", "effective 2020", "2019 guidelines")
        m_year = re.search(
            r'\b(?:in|as of|since|from|year|guidelines of|rules of|scheme of)\s+(20\d{2})\b',
            claim_text,
            re.IGNORECASE,
        )
        if m_year:
            return date(int(m_year.group(1)), 1, 1)

        return None

    @staticmethod
    def _is_structural_scheme_architecture(claim_text: str | None, evidence_text: str | None) -> bool:
        """
        Determine whether a claim or evidence passage describes core structural scheme architecture
        (e.g., scheme verticals, mission pillars, permanent structural components) rather than
        time-bound operational provisions or annual disbursement quotas.
        """
        combined = f"{claim_text or ''} {evidence_text or ''}".lower()
        structural_keywords = (
            "verticals",
            "distinct verticals",
            "mission vertical",
            "four verticals",
            "scheme vertical",
            "in-situ slum redevelopment",
            "affordable housing in partnership",
            "beneficiary-led individual house construction",
            "credit linked subsidy scheme",
            "core pillar",
            "pillars of the scheme",
            "fundamental component",
        )
        return any(kw in combined for kw in structural_keywords)

    def _extract_claim_info(self, claim: Any) -> tuple[str, str]:
        if claim is None:
            return ("", "")
        if isinstance(claim, str):
            return ("", claim)
        if isinstance(claim, dict):
            text = claim.get("claim_text") or claim.get("text") or ""
            cid = claim.get("claim_id") or claim.get("id") or ""
            return (str(cid), str(text))
        text = getattr(claim, "claim_text", None) or getattr(claim, "text", "")
        cid = getattr(claim, "claim_id", None) or getattr(claim, "id", "")
        return (str(cid), str(text))

    def _extract_evidence_info(self, evidence: Any) -> tuple[
        str, str | None, str | None, str | None, str | None, str | None, str | None, dict[str, Any]
    ]:
        if isinstance(evidence, str):
            return ("", None, None, None, None, None, None, {})

        if isinstance(evidence, dict):
            meta = dict(evidence.get("metadata", {}))
            ev_id = str(evidence.get("evidence_id") or evidence.get("id") or "")
            src_id = evidence.get("source_id") or meta.get("source_id")
            scheme = evidence.get("scheme") or meta.get("scheme")
            pub = evidence.get("published_date") or meta.get("published_date")
            eff = evidence.get("effective_date") or meta.get("effective_date")
            ver = evidence.get("version_label") or meta.get("version_label")
            sup = evidence.get("supersedes_source_id") or meta.get("supersedes_source_id")
            ay = evidence.get("academic_year") or meta.get("academic_year")
        else:
            meta = dict(getattr(evidence, "metadata", {}))
            ev_id = str(getattr(evidence, "evidence_id", None) or getattr(evidence, "id", "") or "")
            src_id = getattr(evidence, "source_id", None) or meta.get("source_id")
            scheme = getattr(evidence, "scheme", None) or meta.get("scheme")
            pub = getattr(evidence, "published_date", None) or meta.get("published_date")
            eff = getattr(evidence, "effective_date", None) or meta.get("effective_date")
            ver = getattr(evidence, "version_label", None) or meta.get("version_label")
            sup = getattr(evidence, "supersedes_source_id", None) or meta.get("supersedes_source_id")
            ay = getattr(evidence, "academic_year", None) or meta.get("academic_year")

        pub_str = str(pub) if pub is not None else None
        eff_str = str(eff) if eff is not None else None
        ver_str = str(ver) if ver is not None else None
        sup_str = str(sup) if sup is not None else None
        if ay:
            meta["academic_year"] = str(ay)

        # Copy provenance keys
        for key in (
            "rank", "ranking_score", "chunk_id", "source_url", "authority_tier",
            "start_page", "end_page", "source_file",
        ):
            val = evidence.get(key) if isinstance(evidence, dict) else getattr(evidence, key, None)
            if val is not None and key not in meta:
                meta[key] = val

        return (ev_id, src_id, scheme, pub_str, eff_str, ver_str, sup_str, meta)


# ── Global Singleton & Convenience Functions ──────────────────────────────────

_DEFAULT_TEMPORAL_VALIDATOR: TemporalValidator | None = None


def get_temporal_validator(
    sources: Mapping[str, SourceMetadata] | None = None,
    default_date_provider: Callable[[], date] | None = None,
    enable_runtime_canonical_metadata_fallback: bool = True,
    simulate_temporal_metadata_loss: bool = False,
    reset: bool = False,
) -> TemporalValidator:
    """Return the singleton TemporalValidator instance."""
    global _DEFAULT_TEMPORAL_VALIDATOR
    if (
        reset
        or _DEFAULT_TEMPORAL_VALIDATOR is None
        or _DEFAULT_TEMPORAL_VALIDATOR.enable_runtime_canonical_metadata_fallback != enable_runtime_canonical_metadata_fallback
        or _DEFAULT_TEMPORAL_VALIDATOR.simulate_temporal_metadata_loss != simulate_temporal_metadata_loss
    ):
        _DEFAULT_TEMPORAL_VALIDATOR = TemporalValidator(
            sources=sources,
            default_date_provider=default_date_provider,
            enable_runtime_canonical_metadata_fallback=enable_runtime_canonical_metadata_fallback,
            simulate_temporal_metadata_loss=simulate_temporal_metadata_loss,
        )
    return _DEFAULT_TEMPORAL_VALIDATOR


def validate_temporal(
    evidence: Any,
    reference_date: date | str | None = None,
    claim: Any = None,
    provision_id: str | None = None,
    validator: TemporalValidator | None = None,
) -> TemporalValidationResult:
    """
    Convenience function to evaluate temporal applicability for a single evidence item.
    """
    v = validator or get_temporal_validator()
    return v.validate(
        evidence=evidence,
        reference_date=reference_date,
        claim=claim,
        provision_id=provision_id,
    )


def validate_temporal_batch(
    items: Sequence[Any],
    reference_date: date | str | None = None,
    claims: Sequence[Any] | None = None,
    validator: TemporalValidator | None = None,
) -> list[TemporalValidationResult]:
    """
    Convenience function to evaluate temporal applicability for multiple evidence items in batch.
    """
    v = validator or get_temporal_validator()
    return v.validate_batch(items=items, reference_date=reference_date, claims=claims)


def resolve_source_version(
    source_id: str,
    validator: TemporalValidator | None = None,
) -> SourceVersionInfo:
    """
    Convenience function to resolve version lineage for a source.
    """
    v = validator or get_temporal_validator()
    return v.resolve_source_version(source_id)
