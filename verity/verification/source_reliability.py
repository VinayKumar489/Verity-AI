"""
verity/verification/source_reliability.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
D5 – Source Reliability and Authority Assessment Module.

Evaluates the authority tier, provenance completeness, and metadata integrity
of evidence sources in Verity AI.

Design Principles
-----------------
- **Non-Infallibility**: Tier 1 authoritative sources are not assumed to be
  infallible or automatically factually correct.
- **Document-Type Specificity**: Distinguishes operational guidelines, amendments,
  gazette notifications, FAQs, and PIB press releases. A press release or FAQ is
  never treated as a complete replacement for operational scheme guidelines.
- **Offline Integrity**: Does not perform external network calls. URLs are verified
  syntactically without asserting live accessibility.
- **Provenance Completeness**: Assesses availability of core identifiers and dates
  without fabricating missing data. A missing effective date is recorded as a
  provenance limitation, not proof of falsity.
- **Transparent Scoring**: Deterministic, weighted combination of authority tier,
  provenance completeness, and metadata integrity. Scores are heuristic assessments
  in [0.0, 1.0], not empirically calibrated probabilities.
- **Separation of Concerns**: Does not calculate truth probabilities, semantic
  relevance, NLI entails/contradicts, or temporal validity (handled by C3–C5, D1–D4).

Public API
----------
  AuthorityTier               – Enum of source authority levels (0, 1, 2, 3).
  DocumentType                – Enum of source document categories.
  MetadataIntegrityStatus     – Enum of integrity states (valid, warnings, corrupted).
  ReliabilityLabel            – Enum of heuristic reliability levels (HIGH, MODERATE, LOW, POOR).
  SourceReliabilityConfig     – Immutable configuration for assessment weights and parameters.
  SourceReliabilityResult     – Frozen dataclass with complete source assessment and provenance.
  SourceReliabilityAssessor   – Assessment engine for individual sources and batches.
  assess_source_reliability   – Assess reliability for a single source.
  assess_source_reliability_batch – Batch assessment preserving input sequence.
  get_source_reliability_assessor – Process-level singleton factory.
  SourceReliabilityError      – Base exception for source reliability failures.
  InvalidSourceInputError     – Raised on malformed, null, or unsupported source inputs.
  InvalidReliabilityConfigError – Raised on invalid weights or configuration parameters.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union
from urllib.parse import urlsplit

from verity.ingestion.metadata import (
    DEFAULT_SOURCES_CSV,
    SourceMetadata,
    load_sources_csv,
)

if TYPE_CHECKING:
    from verity.claims.matcher import ClaimEvidenceMatch
    from verity.retrieval.ranker import RankedEvidence
    from verity.schemas import EvidencePassage

logger = logging.getLogger(__name__)


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class SourceReliabilityError(Exception):
    """Base exception for source reliability assessment errors."""


class InvalidSourceInputError(SourceReliabilityError):
    """Raised when an input to the assessor is None, malformed, or of unsupported type."""


class InvalidReliabilityConfigError(SourceReliabilityError):
    """Raised when configuration weights or threshold values are invalid."""


# ── Enumerations ──────────────────────────────────────────────────────────────

class AuthorityTier(int, Enum):
    """
    Authority tier of the document publisher.

    Conventions:
    - Tier 1: Official ministry, scheme portal, gazette, and PIB sources.
    - Tier 2: National aggregators.
    - Tier 3: State government portals.
    - Tier 0: Non-government or unverified sources.
    """

    TIER_0 = 0
    TIER_1 = 1
    TIER_2 = 2
    TIER_3 = 3


class DocumentType(str, Enum):
    """Classified functional type of the source document."""

    OFFICIAL_GUIDELINE = "official_guideline"
    AMENDMENT = "amendment"
    GAZETTE_NOTIFICATION = "gazette_notification"
    FAQ = "faq"
    PIB_ANNOUNCEMENT = "pib_announcement"
    GOVERNMENT_SCHEME_WEBPAGE = "government_scheme_webpage"
    SECONDARY_SUMMARY = "secondary_summary"


class MetadataIntegrityStatus(str, Enum):
    """Status of metadata validation checks."""

    VALID = "valid"
    WARNINGS = "warnings"
    CORRUPTED = "corrupted"


class ReliabilityLabel(str, Enum):
    """Categorical reliability rating derived from overall heuristic score."""

    HIGH = "HIGH"
    MODERATE = "MODERATE"
    LOW = "LOW"
    POOR = "POOR"


# ── Provenance Fields Tracked ─────────────────────────────────────────────────

_PROVENANCE_FIELDS: tuple[str, ...] = (
    "source_id",
    "title",
    "source_url",
    "domain",
    "published_date",
    "effective_date",
    "version_label",
    "source_file",
)


# ── Configuration Model ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class SourceReliabilityConfig:
    """
    Configuration for source reliability and authority assessment.

    Weights must be non-negative and sum to 1.0 (tolerance 1e-4).
    """

    authority_weight: float = 0.50
    provenance_weight: float = 0.30
    integrity_weight: float = 0.20
    tier_scores: Mapping[int, float] = field(
        default_factory=lambda: {
            1: 1.00,
            2: 0.75,
            3: 0.50,
            0: 0.10,
        }
    )
    allowed_gov_domains: tuple[str, ...] = ("gov.in", "nic.in")
    high_threshold: float = 0.85
    moderate_threshold: float = 0.65
    low_threshold: float = 0.40

    def __post_init__(self) -> None:
        # Validate weights
        for name, val in (
            ("authority_weight", self.authority_weight),
            ("provenance_weight", self.provenance_weight),
            ("integrity_weight", self.integrity_weight),
        ):
            if not isinstance(val, (int, float)) or val < 0.0 or val > 1.0:
                raise InvalidReliabilityConfigError(
                    f"{name} must be between 0.0 and 1.0, got {val!r}"
                )

        total_weight = round(
            self.authority_weight + self.provenance_weight + self.integrity_weight, 6
        )
        if abs(total_weight - 1.0) > 1e-4:
            raise InvalidReliabilityConfigError(
                f"Reliability weights must sum to 1.0, got sum={total_weight}"
            )

        # Validate tier scores
        for tier, score in self.tier_scores.items():
            if not isinstance(score, (int, float)) or score < 0.0 or score > 1.0:
                raise InvalidReliabilityConfigError(
                    f"tier_score for tier {tier} must be in [0.0, 1.0], got {score!r}"
                )

        # Validate thresholds
        if not (0.0 <= self.low_threshold <= self.moderate_threshold <= self.high_threshold <= 1.0):
            raise InvalidReliabilityConfigError(
                "Thresholds must satisfy 0.0 <= low <= moderate <= high <= 1.0"
            )


# ── Result Model ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SourceReliabilityResult:
    """
    Shallow-immutable result of source reliability and authority assessment.

    Attributes
    ----------
    source_id                 : Document identifier (e.g. 'PMK_2020_GUIDELINES').
    authority_tier            : Integer tier (1, 2, 3, 0) or None if invalid/unspecified.
    authority_label           : Human-readable authority description.
    source_type               : Functional document type (e.g. 'official_guideline').
    provenance_completeness   : Ratio of available provenance fields in [0.0, 1.0].
    metadata_integrity_status : Integrity outcome ('valid', 'warnings', 'corrupted').
    authority_score           : Authority tier score in [0.0, 1.0].
    provenance_score          : Provenance completeness score in [0.0, 1.0].
    overall_reliability_score : Weighted composite score in [0.0, 1.0].
    reliability_label         : Categorical rating ('HIGH', 'MODERATE', 'LOW', 'POOR').
    warnings                  : Specific warnings and limitations detected for this source.
    explanation               : Narrative summary of the assessment and heuristic limitations.
    source_url                : Canonical source URL (or None).
    doc_title                 : Human-readable document title (or None).
    metadata                  : Original metadata preserved for provenance.
    missing_provenance_fields : List of standard provenance fields that were missing.
    integrity_issues          : Specific integrity problems identified.
    integrity_score           : Internal integrity score in [0.0, 1.0].
    """

    source_id: str
    authority_tier: Optional[int]
    authority_label: str
    source_type: str
    provenance_completeness: float
    metadata_integrity_status: str
    authority_score: float
    provenance_score: float
    overall_reliability_score: float
    reliability_label: str
    warnings: list[str]
    explanation: str
    source_url: Optional[str]
    doc_title: Optional[str]
    metadata: dict[str, Any]
    missing_provenance_fields: list[str] = field(default_factory=list)
    integrity_issues: list[str] = field(default_factory=list)
    integrity_score: float = 1.0


# ── Assessment Engine ─────────────────────────────────────────────────────────

class SourceReliabilityAssessor:
    """
    Engine evaluating source authority, provenance completeness, and metadata integrity.

    Parameters
    ----------
    config          : Optional SourceReliabilityConfig.
    sources_catalog : Optional preloaded mapping of source_id -> SourceMetadata.
    """

    def __init__(
        self,
        config: Optional[SourceReliabilityConfig] = None,
        sources_catalog: Optional[Mapping[str, SourceMetadata]] = None,
    ) -> None:
        self.config = config or SourceReliabilityConfig()
        self._sources_catalog: Optional[Mapping[str, SourceMetadata]] = sources_catalog

    @property
    def sources_catalog(self) -> Mapping[str, SourceMetadata]:
        """Lazily load sources catalogue from default CSV if not explicitly injected."""
        if self._sources_catalog is None:
            if DEFAULT_SOURCES_CSV.exists():
                try:
                    self._sources_catalog = load_sources_csv(DEFAULT_SOURCES_CSV)
                except Exception as exc:
                    logger.warning("Could not auto-load default sources.csv: %s", exc)
                    self._sources_catalog = {}
            else:
                self._sources_catalog = {}
        return self._sources_catalog

    def register_source(self, source: SourceMetadata) -> None:
        """
        Register a source record in the assessor's catalog.
        Safeguard: Refuses to overwrite pre-existing local corpus sources.
        """
        if not source or not getattr(source, "source_id", None):
            raise ValueError("source must be a SourceMetadata with non-empty source_id.")

        catalog = dict(self.sources_catalog)
        sid = source.source_id
        if sid in catalog and not getattr(catalog[sid], "is_external", False):
            raise ValueError(f"Cannot overwrite pre-existing official corpus source record: {sid}")

        catalog[sid] = source
        self._sources_catalog = catalog

    def assess(
        self,
        source: Union[SourceMetadata, RankedEvidence, ClaimEvidenceMatch, EvidencePassage, Mapping[str, Any], str],
    ) -> SourceReliabilityResult:
        """
        Assess authority, provenance, and metadata integrity of a single source.

        Parameters
        ----------
        source : A SourceMetadata instance, RankedEvidence, ClaimEvidenceMatch,
                 EvidencePassage, dictionary with source metadata, or source_id string.

        Returns
        -------
        SourceReliabilityResult : Fully evaluated immutable assessment result.

        Raises
        ------
        InvalidSourceInputError : If source is None, blank, or of unsupported type.
        """
        if source is None:
            raise InvalidSourceInputError("Source input cannot be None.")

        data = self._normalize_source_input(source)

        warnings: list[str] = []

        # 1. Authority assessment
        tier_val, auth_label, auth_score, auth_warnings = self._evaluate_authority(data)
        warnings.extend(auth_warnings)

        # 2. Document type classification
        doc_type, doc_warnings = self._classify_document_type(data)
        warnings.extend(doc_warnings)

        # 3. Provenance completeness
        prov_score, missing_fields, prov_warnings = self._evaluate_provenance(data)
        warnings.extend(prov_warnings)

        # 4. Metadata integrity
        integrity_status, integrity_score, integrity_issues, integ_warnings = self._evaluate_integrity(data)
        warnings.extend(integ_warnings)

        # 5. Overall composite scoring
        overall_score = round(
            self.config.authority_weight * auth_score
            + self.config.provenance_weight * prov_score
            + self.config.integrity_weight * integrity_score,
            4,
        )
        overall_score = max(0.0, min(1.0, overall_score))

        # 6. Reliability label mapping
        rel_label = self._map_reliability_label(overall_score)

        # 7. Explanation generation
        explanation = self._build_explanation(
            source_id=data.get("source_id", ""),
            auth_label=auth_label,
            doc_type=doc_type.value,
            provenance_score=prov_score,
            missing_fields=missing_fields,
            integrity_status=integrity_status.value,
            integrity_issues=integrity_issues,
            overall_score=overall_score,
            rel_label=rel_label.value,
        )

        return SourceReliabilityResult(
            source_id=data.get("source_id", ""),
            authority_tier=tier_val,
            authority_label=auth_label,
            source_type=doc_type.value,
            provenance_completeness=prov_score,
            metadata_integrity_status=integrity_status.value,
            authority_score=auth_score,
            provenance_score=prov_score,
            overall_reliability_score=overall_score,
            reliability_label=rel_label.value,
            warnings=warnings,
            explanation=explanation,
            source_url=data.get("source_url"),
            doc_title=data.get("title"),
            metadata=dict(data.get("_raw_metadata", data)),
            missing_provenance_fields=missing_fields,
            integrity_issues=integrity_issues,
            integrity_score=integrity_score,
        )

    # Alias for compatibility with verification service
    assess_source = assess

    def assess_batch(
        self,
        sources: Sequence[Union[SourceMetadata, RankedEvidence, ClaimEvidenceMatch, EvidencePassage, Mapping[str, Any], str]],
    ) -> list[SourceReliabilityResult]:
        """
        Assess a sequence of sources, strictly preserving input ordering.

        Parameters
        ----------
        sources : Sequence of source objects or identifiers.

        Returns
        -------
        list[SourceReliabilityResult] : Assessment results in original input order.
        """
        if not sources:
            return []

        results: list[SourceReliabilityResult] = []
        for idx, src in enumerate(sources):
            try:
                res = self.assess(src)
                results.append(res)
            except Exception as exc:
                logger.error("Failed to assess source at batch index %d: %s", idx, exc)
                raise

        return results

    # ── Internal Helpers ──────────────────────────────────────────────────────

    def _normalize_source_input(self, source: Any) -> dict[str, Any]:
        """Extract canonical dictionary of source metadata from various input types."""
        if isinstance(source, str):
            clean_str = source.strip()
            if not clean_str:
                raise InvalidSourceInputError("Source string identifier cannot be empty.")
            # Check catalog lookup
            catalog = self.sources_catalog
            if clean_str in catalog:
                meta = catalog[clean_str]
                return self._extract_from_source_metadata(meta)
            # Standalone identifier
            return {
                "source_id": clean_str,
                "title": None,
                "source_url": None,
                "domain": None,
                "doc_type": None,
                "published_date": None,
                "effective_date": None,
                "version_label": None,
                "source_file": None,
                "authority_tier": None,
                "notes": None,
                "_raw_metadata": {"source_id": clean_str},
            }

        if isinstance(source, SourceMetadata):
            return self._extract_from_source_metadata(source)

        if isinstance(source, Mapping):
            # Extract from dictionary
            source_id = str(source.get("source_id", "")).strip()
            title = source.get("title") or source.get("doc_title")
            url = source.get("url") or source.get("source_url")
            domain = source.get("domain")
            doc_type = source.get("doc_type")
            pub_date = source.get("published_date")
            eff_date = source.get("effective_date")
            ver_label = source.get("version_label")
            file_path = source.get("file_path") or source.get("source_file")
            tier = source.get("authority_tier")
            notes = source.get("notes")

            # If catalog lookup can enrich missing fields
            catalog = self.sources_catalog
            if source_id and source_id in catalog:
                cat_meta = self._extract_from_source_metadata(catalog[source_id])
                # Override catalog with explicit non-None dict fields
                for k, v in [
                    ("title", title),
                    ("source_url", url),
                    ("domain", domain),
                    ("doc_type", doc_type),
                    ("published_date", pub_date),
                    ("effective_date", eff_date),
                    ("version_label", ver_label),
                    ("source_file", file_path),
                    ("authority_tier", tier),
                    ("notes", notes),
                ]:
                    if v is not None:
                        cat_meta[k] = v
                cat_meta["_raw_metadata"] = dict(source)
                return cat_meta

            return {
                "source_id": source_id,
                "title": str(title).strip() if title else None,
                "source_url": str(url).strip() if url else None,
                "domain": str(domain).strip() if domain else None,
                "doc_type": str(doc_type).strip() if doc_type else None,
                "published_date": pub_date,
                "effective_date": eff_date,
                "version_label": str(ver_label).strip() if ver_label else None,
                "source_file": str(file_path).strip() if file_path else None,
                "authority_tier": tier,
                "notes": str(notes).strip() if notes else None,
                "_raw_metadata": dict(source),
            }

        # Check for object attributes (RankedEvidence, ClaimEvidenceMatch, EvidencePassage)
        source_id = getattr(source, "source_id", None) or getattr(source, "doc_id", None) or ""
        source_id = str(source_id).strip()
        title = getattr(source, "doc_title", None) or getattr(source, "title", None)
        url = getattr(source, "source_url", None) or getattr(source, "url", None)
        domain = getattr(source, "domain", None)
        pub_date = getattr(source, "published_date", None)
        eff_date = getattr(source, "effective_date", None)
        ver_label = getattr(source, "version_label", None)
        tier = getattr(source, "authority_tier", None)
        file_path = getattr(source, "file_path", None) or getattr(source, "source_file", None)
        doc_type = getattr(source, "doc_type", None)
        notes = getattr(source, "notes", None)

        # Enrich with catalog if known
        catalog = self.sources_catalog
        if source_id and source_id in catalog:
            cat_meta = self._extract_from_source_metadata(catalog[source_id])
            if title is not None:
                cat_meta["title"] = title
            if url is not None:
                cat_meta["source_url"] = url
            if tier is not None:
                cat_meta["authority_tier"] = tier
            cat_meta["_raw_metadata"] = {"source_id": source_id, "object": str(type(source))}
            return cat_meta

        if not source_id and not title and not url:
            raise InvalidSourceInputError(
                f"Unsupported or unidentifiable source object: {type(source).__name__}"
            )

        return {
            "source_id": source_id,
            "title": str(title).strip() if title else None,
            "source_url": str(url).strip() if url else None,
            "domain": str(domain).strip() if domain else None,
            "doc_type": str(doc_type).strip() if doc_type else None,
            "published_date": pub_date,
            "effective_date": eff_date,
            "version_label": str(ver_label).strip() if ver_label else None,
            "source_file": str(file_path).strip() if file_path else None,
            "authority_tier": tier,
            "notes": str(notes).strip() if notes else None,
            "_raw_metadata": {"source_id": source_id, "object": str(type(source))},
        }

    def _extract_from_source_metadata(self, meta: SourceMetadata) -> dict[str, Any]:
        """Convert SourceMetadata into standard dictionary."""
        return {
            "source_id": meta.source_id,
            "title": meta.title,
            "source_url": meta.url,
            "domain": meta.domain,
            "doc_type": meta.doc_type,
            "published_date": meta.published_date,
            "effective_date": meta.effective_date,
            "version_label": meta.version_label,
            "source_file": meta.file_path,
            "authority_tier": meta.authority_tier,
            "notes": meta.notes,
            "_raw_metadata": {
                "source_id": meta.source_id,
                "scheme": meta.scheme,
                "file_path": meta.file_path,
                "authority_tier": meta.authority_tier,
            },
        }

    def _evaluate_authority(self, data: dict[str, Any]) -> tuple[Optional[int], str, float, list[str]]:
        """Evaluate authority tier and assign corresponding score and label."""
        raw_tier = data.get("authority_tier")
        warnings: list[str] = []

        if raw_tier is None:
            warnings.append("Authority tier is not specified (defaulting to Tier 0 score).")
            return None, "Unspecified Authority Tier", self.config.tier_scores.get(0, 0.1), warnings

        # Coerce to integer if possible
        tier_int: Optional[int] = None
        try:
            tier_int = int(raw_tier)
        except (ValueError, TypeError):
            tier_int = None

        if tier_int is None or tier_int not in self.config.tier_scores:
            warnings.append(f"Invalid authority tier: {raw_tier!r} (must be 0, 1, 2, or 3).")
            return None, f"Invalid Authority Tier ({raw_tier})", 0.0, warnings

        score = self.config.tier_scores.get(tier_int, 0.0)

        labels = {
            1: "Tier 1: Official Ministry / Scheme Portal / Gazette / PIB",
            2: "Tier 2: National Aggregator",
            3: "Tier 3: State Government Portal",
            0: "Tier 0: Non-Government / Unverified Source",
        }
        label = labels.get(tier_int, f"Tier {tier_int}")

        if tier_int == 0:
            warnings.append("Tier 0 source: non-government or unverified source.")

        return tier_int, label, score, warnings

    def _classify_document_type(self, data: dict[str, Any]) -> tuple[DocumentType, list[str]]:
        """Determine the functional document type and associated caveats."""
        title = (data.get("title") or "").lower()
        source_id = (data.get("source_id") or "").lower()
        notes = (data.get("notes") or "").lower()
        url = (data.get("source_url") or "").lower()
        doc_type_val = (data.get("doc_type") or "").lower()
        ver_label = (data.get("version_label") or "").lower()
        tier = data.get("authority_tier")

        warnings: list[str] = []

        combined = f"{title} {source_id} {notes} {ver_label}"

        # 1. Amendment
        if any(kw in combined for kw in ("amendment", "amendments", "corrigendum", "addendum")):
            warnings.append(
                "Document is an amendment: modifies specific provisions and must be read alongside principal guidelines."
            )
            return DocumentType.AMENDMENT, warnings

        # 2. Gazette notification
        if any(kw in combined for kw in ("gazette", "notification", "notified", "g.s.r.", "s.o.")):
            return DocumentType.GAZETTE_NOTIFICATION, warnings

        # 3. FAQ
        if any(kw in combined or "faq" in url for kw in ("faq", "frequently asked questions", "frequently-asked")):
            warnings.append(
                "Document is an FAQ: provides clarificatory answers but formal operational guidelines take legal precedence."
            )
            return DocumentType.FAQ, warnings

        # 4. PIB Announcement
        if "pib.gov.in" in url or any(kw in combined for kw in ("pib", "press release", "cabinet approves")):
            warnings.append(
                "Document is a PIB announcement: reports executive/cabinet approvals; does not replace operational guidelines."
            )
            return DocumentType.PIB_ANNOUNCEMENT, warnings

        # 5. Official Guideline / Operational Manual
        if any(kw in combined for kw in ("guideline", "guidelines", "operation manual", "operational manual", "rules")):
            return DocumentType.OFFICIAL_GUIDELINE, warnings

        # 6. Secondary Summary (Tier 0 or summary keywords)
        if tier == 0 or any(kw in combined for kw in ("summary", "unofficial", "secondary", "blog", "news")):
            warnings.append("Document is a secondary or non-official summary; lacks official statutory authority.")
            return DocumentType.SECONDARY_SUMMARY, warnings

        # 7. Webpage / Portal
        if doc_type_val == "html" or any(kw in combined or kw in url for kw in ("portal", "index", "home", "schemes")):
            return DocumentType.GOVERNMENT_SCHEME_WEBPAGE, warnings

        # Fallback based on tier
        if tier == 1:
            return DocumentType.OFFICIAL_GUIDELINE, warnings

        return DocumentType.GOVERNMENT_SCHEME_WEBPAGE, warnings

    def _evaluate_provenance(self, data: dict[str, Any]) -> tuple[float, list[str], list[str]]:
        """Assess presence of required provenance fields without fabricating missing data."""
        missing: list[str] = []
        warnings: list[str] = []

        for field_name in _PROVENANCE_FIELDS:
            val = data.get(field_name)
            if val is None or (isinstance(val, str) and not val.strip()):
                missing.append(field_name)

        total_fields = len(_PROVENANCE_FIELDS)
        present_count = total_fields - len(missing)
        score = round(present_count / float(total_fields), 4)

        # Note specific missing fields with appropriate nuances
        if "source_id" in missing:
            warnings.append("Missing source identifier: provenance tracking severely limited.")
        if "title" in missing:
            warnings.append("Missing document title: unverified document heading.")
        if "source_url" in missing:
            warnings.append("Missing source URL: original hosting endpoint unavailable.")
        if "published_date" in missing:
            warnings.append("Missing publication date: temporal provenance is indeterminate.")
        if "effective_date" in missing:
            warnings.append("Missing policy effective date (provenance limitation - operational effective date not specified).")
        if "source_file" in missing:
            warnings.append("Missing local source file path: offline evidence artifact not anchored.")

        return score, missing, warnings

    def _evaluate_integrity(
        self, data: dict[str, Any]
    ) -> tuple[MetadataIntegrityStatus, float, list[str], list[str]]:
        """Perform metadata consistency and syntactic validity checks."""
        issues: list[str] = []
        warnings: list[str] = []
        score = 1.0

        # Check 1: source_id validity
        source_id = data.get("source_id")
        if not source_id or not str(source_id).strip():
            issues.append("Missing or blank source_id.")
            score -= 0.50

        # Check 2: Document title validity
        title = data.get("title")
        if not title or not str(title).strip():
            issues.append("Missing or blank document title.")
            score -= 0.20

        # Check 3: URL format and domain consistency
        url = data.get("source_url")
        domain = data.get("domain")

        if url:
            try:
                parts = urlsplit(url)
                if not parts.scheme or parts.scheme not in ("http", "https") or not parts.netloc:
                    issues.append(f"Invalid URL format: '{url}' (scheme must be http/https with valid host).")
                    score -= 0.30
                else:
                    host = parts.netloc.lower()
                    if ":" in host:
                        host = host.split(":")[0]

                    # Domain mismatch check
                    if domain:
                        clean_dom = domain.strip().lower()
                        if clean_dom not in host and host not in clean_dom:
                            issues.append(
                                f"Domain mismatch: domain '{domain}' does not match URL host '{host}'."
                            )
                            score -= 0.20

                    # Government domain warning check
                    is_gov = any(host.endswith(gd) or host == gd for gd in self.config.allowed_gov_domains)
                    tier = data.get("authority_tier")
                    if tier in (1, 2) and not is_gov:
                        warnings.append(
                            f"Host '{host}' is not on the allowed government domains ({', '.join(self.config.allowed_gov_domains)})."
                        )
            except Exception as exc:
                issues.append(f"Malformed URL '{url}': {exc}")
                score -= 0.30

            # Offline safety note
            warnings.append("URL syntax validated offline; live network reachability was not verified.")

        # Check 4: Date syntax and range validation
        pub_date = data.get("published_date")
        eff_date = data.get("effective_date")

        for d_name, d_val in (("published_date", pub_date), ("effective_date", eff_date)):
            if d_val is not None:
                parsed_d = self._validate_date(d_val)
                if parsed_d is None:
                    issues.append(f"Invalid date format or impossible date for {d_name}: {d_val!r}.")
                    score -= 0.30
                elif not (1947 <= parsed_d.year <= 2100):
                    issues.append(f"Date out of valid historical range for {d_name}: {parsed_d.year}.")
                    score -= 0.30

        # Check 5: Authority tier validation
        tier = data.get("authority_tier")
        if tier is not None:
            try:
                t_int = int(tier)
                if t_int not in self.config.tier_scores:
                    issues.append(f"Invalid authority tier: {tier!r} (must be one of {sorted(self.config.tier_scores.keys())}).")
                    score -= 0.40
            except (ValueError, TypeError):
                issues.append(f"Non-integer authority tier: {tier!r}.")
                score -= 0.40

        # Check 6: Document type vs file path consistency
        doc_type = data.get("doc_type")
        file_path = data.get("source_file")
        if doc_type and file_path:
            clean_type = str(doc_type).strip().lower()
            ext = Path(file_path).suffix.lower().lstrip(".")
            if ext and clean_type in ("pdf", "html"):
                if (clean_type == "pdf" and ext != "pdf") or (clean_type == "html" and ext not in ("html", "htm")):
                    issues.append(
                        f"Inconsistent document metadata: doc_type '{doc_type}' conflicts with file extension '.{ext}'."
                    )
                    score -= 0.20

        score = max(0.0, min(1.0, round(score, 4)))

        # Determine integrity status
        critical_issues = any(
            kw in issue
            for issue in issues
            for kw in ("source_id", "authority tier", "Invalid date", "Malformed URL")
        )
        if not issues:
            status = MetadataIntegrityStatus.VALID
        elif critical_issues or score < 0.50:
            status = MetadataIntegrityStatus.CORRUPTED
        else:
            status = MetadataIntegrityStatus.WARNINGS

        return status, score, issues, warnings

    def _validate_date(self, val: Any) -> Optional[date]:
        """Validate date object or parse date string safely."""
        if isinstance(val, date):
            return val
        if isinstance(val, datetime):
            return val.date()

        if not isinstance(val, str):
            return None

        val_str = val.strip()
        if not val_str:
            return None

        # Standard ISO formats
        for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
            try:
                if fmt == "%Y-%m-%d":
                    return date.fromisoformat(val_str)
                elif fmt == "%Y-%m":
                    parts = val_str.split("-")
                    if len(parts) == 2 and 1 <= int(parts[1]) <= 12:
                        return date(int(parts[0]), int(parts[1]), 1)
                elif fmt == "%Y":
                    if len(val_str) == 4 and val_str.isdigit():
                        return date(int(val_str), 1, 1)
            except (ValueError, TypeError):
                continue

        # Academic / financial year notation (e.g. '2025-26')
        ac_match = re.match(r"^(\d{4})-(\d{2})$", val_str)
        if ac_match:
            try:
                y1 = int(ac_match.group(1))
                return date(y1, 4, 1)  # Indian financial / academic year starts April 1
            except ValueError:
                pass

        return None

    def _map_reliability_label(self, score: float) -> ReliabilityLabel:
        """Map composite reliability score to rating label."""
        if score >= self.config.high_threshold:
            return ReliabilityLabel.HIGH
        elif score >= self.config.moderate_threshold:
            return ReliabilityLabel.MODERATE
        elif score >= self.config.low_threshold:
            return ReliabilityLabel.LOW
        else:
            return ReliabilityLabel.POOR

    def _build_explanation(
        self,
        source_id: str,
        auth_label: str,
        doc_type: str,
        provenance_score: float,
        missing_fields: list[str],
        integrity_status: str,
        integrity_issues: list[str],
        overall_score: float,
        rel_label: str,
    ) -> str:
        """Construct clear narrative explanation of the assessment."""
        sid_str = source_id or "[Unidentified Source]"
        prov_pct = round(provenance_score * 100, 1)

        missing_str = ", ".join(missing_fields) if missing_fields else "none"
        issues_str = "; ".join(integrity_issues) if integrity_issues else "none detected"

        return (
            f"Source '{sid_str}' evaluated as {auth_label} ({doc_type}). "
            f"Provenance completeness: {prov_pct}% (missing: {missing_str}). "
            f"Metadata integrity: {integrity_status} (issues: {issues_str}). "
            f"Composite reliability score: {overall_score:.4f} ({rel_label}). "
            "Note: Reliability assessment is a heuristic evaluation of authority and metadata integrity; "
            "it does not guarantee substantive factual correctness or supersede temporal applicability."
        )


# ── Process Singleton & Convenience Functions ─────────────────────────────────

_ASSESSOR_SINGLETON: Optional[SourceReliabilityAssessor] = None


def get_source_reliability_assessor(
    config: Optional[SourceReliabilityConfig] = None,
) -> SourceReliabilityAssessor:
    """Retrieve or initialize the process-level SourceReliabilityAssessor singleton."""
    global _ASSESSOR_SINGLETON
    if _ASSESSOR_SINGLETON is None or config is not None:
        _ASSESSOR_SINGLETON = SourceReliabilityAssessor(config=config)
    return _ASSESSOR_SINGLETON


def assess_source_reliability(
    source: Union[SourceMetadata, RankedEvidence, ClaimEvidenceMatch, EvidencePassage, Mapping[str, Any], str],
    *,
    config: Optional[SourceReliabilityConfig] = None,
) -> SourceReliabilityResult:
    """
    Assess authority, provenance completeness, and metadata integrity of a single source.

    Parameters
    ----------
    source : SourceMetadata, RankedEvidence, ClaimEvidenceMatch, EvidencePassage,
             metadata dictionary, or source_id string.
    config : Optional custom SourceReliabilityConfig.

    Returns
    -------
    SourceReliabilityResult : Immutable assessment output.
    """
    assessor = get_source_reliability_assessor(config) if config is None else SourceReliabilityAssessor(config)
    return assessor.assess(source)


def assess_source_reliability_batch(
    sources: Sequence[Union[SourceMetadata, RankedEvidence, ClaimEvidenceMatch, EvidencePassage, Mapping[str, Any], str]],
    *,
    config: Optional[SourceReliabilityConfig] = None,
) -> list[SourceReliabilityResult]:
    """
    Assess a sequence of sources, preserving input ordering.

    Parameters
    ----------
    sources : Sequence of source metadata objects, records, or identifiers.
    config  : Optional custom SourceReliabilityConfig.

    Returns
    -------
    list[SourceReliabilityResult] : Immutable assessment outputs in identical order.
    """
    assessor = get_source_reliability_assessor(config) if config is None else SourceReliabilityAssessor(config)
    return assessor.assess_batch(sources)
