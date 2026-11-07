"""
verity/verification/provenance.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
D6 – Source Freshness and Provenance Validation Module.

Performs deterministic, offline validation of source identity, evidence-to-document
traceability, document integrity (via SHA-256 fingerprints), acquisition age,
and source verification freshness.

Core Distinctions
-----------------
- **Acquisition Age**: Time elapsed since the document was locally downloaded.
- **Source Verification Age**: Time elapsed since the original source was independently verified.
- **Document Integrity**: Consistency between the current local document bytes and the
  recorded ingestion SHA-256 fingerprint.
- **Traceability**: Linkage between evidence ID, chunk ID, source ID, source file, and page number.
- **Policy Applicability**: Governed by D3; D6 validates provenance records and freshness,
  not legal supersession or substantive truth.

Public API
----------
  SourceIdentityStatus          – Status of source identification and record linkage.
  TraceabilityStatus            – Status of evidence-to-document chain of custody.
  DocumentIntegrityStatus       – Status of SHA-256 file fingerprint comparison.
  FreshnessStatus               – Categorical freshness rating (FRESH, AGING, STALE, UNKNOWN).
  DocumentFingerprintRegistry   – Registry for recording and querying expected SHA-256 fingerprints.
  ProvenanceValidationConfig    – Immutable configuration with freshness thresholds and reference dates.
  ProvenanceValidationResult    – Frozen dataclass containing complete provenance validation outcomes.
  ProvenanceValidator           – Validation engine for individual evidence items and batches.
  compute_file_sha256           – Compute SHA-256 hex digest of a local document file.
  validate_provenance           – Validate provenance for a single evidence item.
  validate_provenance_batch     – Batch validation preserving input order.
  get_provenance_validator      – Process-level singleton factory.
  ProvenanceError               – Base exception for provenance validation errors.
  InvalidProvenanceInputError   – Raised on null, malformed, or unsupported inputs.
  InvalidProvenanceConfigError  – Raised on invalid configuration parameters or thresholds.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

from verity.ingestion.metadata import (
    DEFAULT_SOURCES_CSV,
    SourceMetadata,
    load_sources_csv,
)

if TYPE_CHECKING:
    from verity.claims.matcher import ClaimEvidenceMatch
    from verity.ingestion.chunker import Chunk
    from verity.retrieval.ranker import RankedEvidence
    from verity.retrieval.retriever import EvidenceResult
    from verity.schemas import EvidencePassage

logger = logging.getLogger(__name__)

# Project root (two levels up from this file)
_PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class ProvenanceError(Exception):
    """Base exception for all D6 provenance validation errors."""


class InvalidProvenanceInputError(ProvenanceError):
    """Raised when an input to the provenance validator is None, malformed, or invalid."""


class InvalidProvenanceConfigError(ProvenanceError):
    """Raised when configuration parameters or freshness thresholds are invalid."""


# ── Enumerations ──────────────────────────────────────────────────────────────

class SourceIdentityStatus(str, Enum):
    """Status of source record linkage and identification."""

    VERIFIED = "verified"
    MISSING_SOURCE = "missing_source"
    SOURCE_ID_MISMATCH = "source_id_mismatch"
    SOURCE_RECORD_AMBIGUOUS = "source_record_ambiguous"
    UNDETERMINED = "undetermined"


class TraceabilityStatus(str, Enum):
    """Status of evidence-to-document chain of custody."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    BROKEN = "broken"
    UNDETERMINED = "undetermined"


class DocumentIntegrityStatus(str, Enum):
    """Status of document byte integrity and SHA-256 fingerprint verification."""

    MATCH = "match"
    MISMATCH = "mismatch"
    FINGERPRINT_MISSING = "fingerprint_missing"
    DOCUMENT_UNAVAILABLE = "document_unavailable"
    UNDETERMINED = "undetermined"


class FreshnessStatus(str, Enum):
    """Freshness classification based on independent source verification timestamps."""

    FRESH = "fresh"
    AGING = "aging"
    STALE = "stale"
    UNKNOWN = "unknown"


# ── Fingerprint Registry ──────────────────────────────────────────────────────

def compute_file_sha256(file_path: Union[str, Path]) -> str:
    """
    Compute the SHA-256 hexadecimal digest of a local file in 64KB chunks.

    Parameters
    ----------
    file_path : Path to the local document file.

    Returns
    -------
    str : Lowercase 64-character hexadecimal SHA-256 digest.

    Raises
    ------
    FileNotFoundError : If the file does not exist.
    OSError           : If the file cannot be read.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document file not found: {path}")

    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


class DocumentFingerprintRegistry:
    """
    Registry managing expected SHA-256 document fingerprints recorded at ingestion.

    Supports JSON-based serialization with versioned schemas.
    """

    def __init__(self, fingerprints: Optional[Mapping[str, str]] = None) -> None:
        self._fingerprints: dict[str, str] = {
            k.strip(): v.strip().lower() for k, v in (fingerprints or {}).items()
        }

    def register(self, source_id: str, sha256_hash: str) -> None:
        """Register or update an expected SHA-256 fingerprint for a source ID."""
        if not source_id or not str(source_id).strip():
            raise ValueError("source_id must be a non-empty string.")
        if not sha256_hash or len(sha256_hash.strip()) != 64:
            raise ValueError("sha256_hash must be a valid 64-character hexadecimal string.")
        self._fingerprints[source_id.strip()] = sha256_hash.strip().lower()

    def get(self, source_id: str) -> Optional[str]:
        """Look up the expected SHA-256 fingerprint for a source ID, or None if unrecorded."""
        return self._fingerprints.get(source_id.strip()) if source_id else None

    def __contains__(self, source_id: str) -> bool:
        return source_id.strip() in self._fingerprints if source_id else False

    def __len__(self) -> int:
        return len(self._fingerprints)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable representation with schema version."""
        return {
            "schema_version": "1.0",
            "fingerprints": dict(self._fingerprints),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DocumentFingerprintRegistry:
        """Construct registry from parsed JSON manifest data."""
        fps = data.get("fingerprints", {})
        if not isinstance(fps, Mapping):
            raise ValueError("Invalid manifest format: 'fingerprints' must be a mapping.")
        return cls(fingerprints=fps)

    def save_json(self, file_path: Union[str, Path]) -> None:
        """Save registry to a JSON manifest file safely."""
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(self.to_dict(), indent=2, sort_keys=True)
        p.write_text(content, encoding="utf-8")

    @classmethod
    def load_json(cls, file_path: Union[str, Path]) -> DocumentFingerprintRegistry:
        """Load registry from a JSON manifest file."""
        p = Path(file_path)
        if not p.is_file():
            raise FileNotFoundError(f"Fingerprint manifest not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ── Configuration Model ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class ProvenanceValidationConfig:
    """
    Configuration for source freshness and provenance validation.

    Parameters
    ----------
    fresh_threshold_days   : Maximum age in days for a source verification to be considered FRESH (default 90).
    stale_threshold_days   : Age in days beyond which a source verification is considered STALE (default 365).
    fingerprint_algorithm  : Hash algorithm for integrity checks (default 'sha256').
    strict_traceability    : If True, missing page numbers trigger BROKEN rather than PARTIAL traceability.
    reference_date         : Explicit evaluation date for deterministic testing; defaults to current date.
    """

    fresh_threshold_days: int = 90
    stale_threshold_days: int = 365
    fingerprint_algorithm: str = "sha256"
    strict_traceability: bool = False
    reference_date: Optional[date] = None

    def __post_init__(self) -> None:
        if self.fresh_threshold_days < 0:
            raise InvalidProvenanceConfigError(
                f"fresh_threshold_days must be >= 0, got {self.fresh_threshold_days}"
            )
        if self.stale_threshold_days < self.fresh_threshold_days:
            raise InvalidProvenanceConfigError(
                f"stale_threshold_days ({self.stale_threshold_days}) must be >= "
                f"fresh_threshold_days ({self.fresh_threshold_days})"
            )
        if self.fingerprint_algorithm.lower() != "sha256":
            raise InvalidProvenanceConfigError(
                f"Unsupported fingerprint algorithm: {self.fingerprint_algorithm!r}. Only 'sha256' is supported."
            )


# ── Result Model ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ProvenanceValidationResult:
    """
    Immutable representation of source freshness and provenance validation outcomes.

    Attributes
    ----------
    source_id                    : Document identifier from sources.csv (or blank).
    evidence_id                  : Unique evidence identifier (or None).
    chunk_id                     : Underlying document chunk ID (or None).
    source_identity_status       : Outcome of source linkage verification.
    traceability_status          : Degree of evidence-to-document chain of custody.
    document_integrity_status    : Status of SHA-256 fingerprint verification.
    freshness_status             : Verification freshness (FRESH, AGING, STALE, UNKNOWN).
    acquisition_age_days         : Days elapsed since document was locally downloaded (or None).
    source_verification_age_days : Days elapsed since source was independently verified (or None).
    expected_fingerprint         : Ingestion SHA-256 digest recorded in registry (or None).
    actual_fingerprint           : SHA-256 digest calculated from local file bytes (or None).
    source_file                  : Path to local document file (or None).
    page_number                  : Page reference in document (or None).
    warnings                     : Specific provenance and freshness warnings.
    explanation                  : Clear human-readable summary of validation findings.
    metadata                     : Preserved source and evidence metadata dictionary.
    """

    source_id: str
    evidence_id: Optional[str]
    chunk_id: Optional[str]
    source_identity_status: SourceIdentityStatus
    traceability_status: TraceabilityStatus
    document_integrity_status: DocumentIntegrityStatus
    freshness_status: FreshnessStatus
    acquisition_age_days: Optional[int]
    source_verification_age_days: Optional[int]
    expected_fingerprint: Optional[str]
    actual_fingerprint: Optional[str]
    source_file: Optional[str]
    page_number: Optional[int]
    warnings: list[str]
    explanation: str
    metadata: dict[str, Any]


# ── Validation Engine ─────────────────────────────────────────────────────────

class ProvenanceValidator:
    """
    Engine evaluating source identity, traceability, document integrity, and freshness.

    Parameters
    ----------
    config               : Optional ProvenanceValidationConfig.
    sources_catalog      : Optional mapping of source_id -> SourceMetadata.
    fingerprint_registry : Optional DocumentFingerprintRegistry with expected SHA-256 hashes.
    """

    def __init__(
        self,
        config: Optional[ProvenanceValidationConfig] = None,
        sources_catalog: Optional[Mapping[str, SourceMetadata]] = None,
        fingerprint_registry: Optional[DocumentFingerprintRegistry] = None,
    ) -> None:
        self.config = config or ProvenanceValidationConfig()
        self._sources_catalog: Optional[Mapping[str, SourceMetadata]] = sources_catalog
        self.fingerprint_registry = fingerprint_registry or DocumentFingerprintRegistry()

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

    def register_source(
        self,
        source: SourceMetadata,
        expected_sha256: Optional[str] = None,
    ) -> None:
        """
        Register a source record in the validator's catalog and expected fingerprint registry.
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

        if expected_sha256:
            existing_fp = self.fingerprint_registry.get(sid)
            if existing_fp and existing_fp != expected_sha256.lower() and not sid.startswith("EXT_"):
                raise ValueError(f"Cannot overwrite pre-existing fingerprint for: {sid}")
            self.fingerprint_registry.register(sid, expected_sha256)

    def validate(self, evidence: Any) -> ProvenanceValidationResult:
        """
        Validate source identity, traceability, integrity, and freshness of an evidence item.

        Parameters
        ----------
        evidence : An EvidenceResult, RankedEvidence, ClaimEvidenceMatch, Chunk,
                   EvidencePassage, SourceMetadata, dictionary, or source_id string.

        Returns
        -------
        ProvenanceValidationResult : Immutable result with comprehensive provenance audit.

        Raises
        ------
        InvalidProvenanceInputError : If evidence is None or blank.
        """
        if evidence is None:
            raise InvalidProvenanceInputError("Evidence input cannot be None.")

        data = self._extract_evidence_data(evidence)
        warnings: list[str] = []

        ref_date = self.config.reference_date or date.today()

        # 1. Source Identity Validation
        identity_status, resolved_meta, id_warnings = self._validate_source_identity(data)
        warnings.extend(id_warnings)

        # 2. Evidence Traceability Validation
        traceability_status, page_num, trace_warnings = self._validate_traceability(
            data, resolved_meta, identity_status
        )
        warnings.extend(trace_warnings)

        # 3. Document Integrity Validation (SHA-256)
        integrity_status, actual_fp, expected_fp, resolved_path, fp_warnings = (
            self._validate_document_integrity(data, resolved_meta)
        )
        warnings.extend(fp_warnings)

        # 4. Freshness and Age Assessment
        freshness_status, acq_age, ver_age, fresh_warnings = self._assess_freshness(
            data, resolved_meta, ref_date
        )
        warnings.extend(fresh_warnings)

        # 5. Build Explanation
        source_id = data.get("source_id") or ""
        evidence_id = data.get("evidence_id")
        chunk_id = data.get("chunk_id")

        explanation = self._build_explanation(
            source_id=source_id,
            evidence_id=evidence_id,
            chunk_id=chunk_id,
            identity_status=identity_status,
            traceability_status=traceability_status,
            integrity_status=integrity_status,
            freshness_status=freshness_status,
            acq_age=acq_age,
            ver_age=ver_age,
            warnings=warnings,
        )

        return ProvenanceValidationResult(
            source_id=source_id,
            evidence_id=evidence_id,
            chunk_id=chunk_id,
            source_identity_status=identity_status,
            traceability_status=traceability_status,
            document_integrity_status=integrity_status,
            freshness_status=freshness_status,
            acquisition_age_days=acq_age,
            source_verification_age_days=ver_age,
            expected_fingerprint=expected_fp,
            actual_fingerprint=actual_fp,
            source_file=resolved_path,
            page_number=page_num,
            warnings=warnings,
            explanation=explanation,
            metadata=dict(data.get("_raw_metadata", data)),
        )

    def validate_batch(self, evidence_list: Sequence[Any]) -> list[ProvenanceValidationResult]:
        """
        Validate a sequence of evidence items, preserving exact input ordering.

        Parameters
        ----------
        evidence_list : Sequence of evidence items or metadata records.

        Returns
        -------
        list[ProvenanceValidationResult] : Results in identical order.
        """
        if not evidence_list:
            return []

        results: list[ProvenanceValidationResult] = []
        for idx, item in enumerate(evidence_list):
            try:
                res = self.validate(item)
                results.append(res)
            except Exception as exc:
                logger.error("Failed to validate evidence at batch index %d: %s", idx, exc)
                raise
        return results

    # ── Internal Validation Steps ─────────────────────────────────────────────

    def _extract_evidence_data(self, item: Any) -> dict[str, Any]:
        """Extract canonical dictionary of provenance fields from various input types."""
        if isinstance(item, str):
            clean_str = item.strip()
            if not clean_str:
                raise InvalidProvenanceInputError("Evidence string identifier cannot be empty.")
            return {
                "source_id": clean_str,
                "evidence_id": None,
                "chunk_id": None,
                "source_file": None,
                "page_number": None,
                "downloaded_date": None,
                "last_verified_at": None,
                "_raw_metadata": {"source_id": clean_str},
            }

        if isinstance(item, Mapping):
            source_id = str(item.get("source_id", "") or item.get("doc_id", "")).strip()
            evidence_id = item.get("evidence_id") or item.get("id")
            chunk_id = item.get("chunk_id")
            file_path = item.get("source_file") or item.get("file_path")
            page_num = (
                item.get("page_number")
                or item.get("start_page")
                or item.get("page")
            )
            downloaded = item.get("downloaded_date")
            verified = item.get("last_verified_at") or item.get("verification_date")
            expected_fp = item.get("expected_fingerprint") or item.get("sha256")

            return {
                "source_id": source_id,
                "evidence_id": str(evidence_id) if evidence_id else None,
                "chunk_id": str(chunk_id) if chunk_id else None,
                "source_file": str(file_path) if file_path else None,
                "page_number": int(page_num) if page_num is not None else None,
                "downloaded_date": downloaded,
                "last_verified_at": verified,
                "expected_fingerprint": expected_fp,
                "_raw_metadata": dict(item),
            }

        if isinstance(item, SourceMetadata):
            return {
                "source_id": item.source_id,
                "evidence_id": None,
                "chunk_id": None,
                "source_file": item.file_path,
                "page_number": None,
                "downloaded_date": item.downloaded_date,
                "last_verified_at": None,
                "expected_fingerprint": None,
                "_raw_metadata": {
                    "source_id": item.source_id,
                    "file_path": item.file_path,
                    "scheme": item.scheme,
                },
            }

        # Check for Chunk, RankedEvidence, EvidenceResult, ClaimEvidenceMatch, EvidencePassage
        source_id = getattr(item, "source_id", None) or getattr(item, "doc_id", None) or ""
        meta_dict = getattr(item, "metadata", {}) or {}
        if not source_id and isinstance(meta_dict, Mapping):
            source_id = meta_dict.get("source_id", "")

        evidence_id = getattr(item, "evidence_id", None) or getattr(item, "id", None)
        chunk_id = getattr(item, "chunk_id", None)

        file_path = (
            getattr(item, "source_file", None)
            or getattr(item, "file_path", None)
            or (meta_dict.get("source_file") if isinstance(meta_dict, Mapping) else None)
            or (meta_dict.get("file_path") if isinstance(meta_dict, Mapping) else None)
        )

        page_num = (
            getattr(item, "page_number", None)
            or getattr(item, "start_page", None)
            or getattr(item, "page", None)
            or (meta_dict.get("start_page") if isinstance(meta_dict, Mapping) else None)
            or (meta_dict.get("page") if isinstance(meta_dict, Mapping) else None)
        )

        downloaded = getattr(item, "downloaded_date", None) or (
            meta_dict.get("downloaded_date") if isinstance(meta_dict, Mapping) else None
        )
        verified = (
            getattr(item, "last_verified_at", None)
            or getattr(item, "verification_date", None)
            or (meta_dict.get("last_verified_at") if isinstance(meta_dict, Mapping) else None)
            or (meta_dict.get("verification_date") if isinstance(meta_dict, Mapping) else None)
        )
        expected_fp = (
            getattr(item, "expected_fingerprint", None)
            or getattr(item, "sha256", None)
            or (meta_dict.get("expected_fingerprint") if isinstance(meta_dict, Mapping) else None)
            or (meta_dict.get("sha256") if isinstance(meta_dict, Mapping) else None)
        )

        return {
            "source_id": str(source_id).strip(),
            "evidence_id": str(evidence_id) if evidence_id else None,
            "chunk_id": str(chunk_id) if chunk_id else None,
            "source_file": str(file_path) if file_path else None,
            "page_number": int(page_num) if page_num is not None else None,
            "downloaded_date": downloaded,
            "last_verified_at": verified,
            "expected_fingerprint": expected_fp,
            "_raw_metadata": {"source_id": str(source_id), "type": type(item).__name__},
        }

    def _validate_source_identity(
        self, data: dict[str, Any]
    ) -> tuple[SourceIdentityStatus, Optional[SourceMetadata], list[str]]:
        """Verify that the evidence references a known and unique source catalog record."""
        source_id = data.get("source_id")
        warnings: list[str] = []

        if not source_id:
            warnings.append("Missing source identifier: evidence is not linked to any source record.")
            return SourceIdentityStatus.MISSING_SOURCE, None, warnings

        catalog = self.sources_catalog
        if source_id not in catalog:
            warnings.append(f"Unrecognized source ID '{source_id}': not found in sources catalog.")
            return SourceIdentityStatus.MISSING_SOURCE, None, warnings

        meta = catalog[source_id]

        # Check if the evidence references a file path that contradicts the catalog record
        ev_file = data.get("source_file")
        if ev_file and meta.file_path:
            norm_ev = self._normalize_path(ev_file)
            norm_meta = self._normalize_path(meta.file_path)

            ev_parts = PurePosixPath(norm_ev).parts
            meta_parts = PurePosixPath(norm_meta).parts
            overlap = min(len(ev_parts), len(meta_parts))

            # If both have at least 2 path components and filenames/directories conflict
            if overlap >= 2 and ev_parts[-overlap:] != meta_parts[-overlap:]:
                warnings.append(
                    f"Source ID mismatch: evidence file '{ev_file}' conflicts with catalog file '{meta.file_path}'."
                )
                return SourceIdentityStatus.SOURCE_ID_MISMATCH, meta, warnings

        return SourceIdentityStatus.VERIFIED, meta, warnings

    def _validate_traceability(
        self,
        data: dict[str, Any],
        resolved_meta: Optional[SourceMetadata],
        identity_status: SourceIdentityStatus,
    ) -> tuple[TraceabilityStatus, Optional[int], list[str]]:
        """Validate linkage between evidence ID, chunk ID, source document, and page number."""
        warnings: list[str] = []

        evidence_id = data.get("evidence_id")
        chunk_id = data.get("chunk_id")
        page_num = data.get("page_number")
        source_id = data.get("source_id")

        if not chunk_id:
            warnings.append("Missing chunk ID: passage cannot be pinpointed to an ingested text chunk.")

        if not evidence_id:
            warnings.append("Missing evidence ID: passage lacks verification pipeline identifier.")

        # Check if source identity is broken or mismatched
        if identity_status in (
            SourceIdentityStatus.MISSING_SOURCE,
            SourceIdentityStatus.SOURCE_ID_MISMATCH,
            SourceIdentityStatus.SOURCE_RECORD_AMBIGUOUS,
        ):
            warnings.append(
                f"Broken traceability due to source identity status '{identity_status.value}'."
            )
            return TraceabilityStatus.BROKEN, page_num, warnings

        # If chunk_id is missing, traceability cannot be complete
        if not chunk_id:
            return TraceabilityStatus.BROKEN, page_num, warnings

        # Check page reference
        if page_num is None:
            warnings.append("Missing page number: document-level traceability only (no specific page).")
            if self.config.strict_traceability:
                return TraceabilityStatus.BROKEN, None, warnings
            return TraceabilityStatus.PARTIAL, None, warnings

        if page_num < 1:
            warnings.append(f"Invalid page number '{page_num}': page numbers must be >= 1.")
            return TraceabilityStatus.BROKEN, None, warnings

        return TraceabilityStatus.COMPLETE, page_num, warnings

    def _validate_document_integrity(
        self, data: dict[str, Any], resolved_meta: Optional[SourceMetadata]
    ) -> tuple[DocumentIntegrityStatus, Optional[str], Optional[str], Optional[str], list[str]]:
        """Compute local document SHA-256 and compare against recorded ingestion fingerprint."""
        warnings: list[str] = []

        source_id = data.get("source_id") or ""
        file_path_str = data.get("source_file") or (resolved_meta.file_path if resolved_meta else None)

        if not file_path_str:
            warnings.append("Document file path is undetermined.")
            return DocumentIntegrityStatus.UNDETERMINED, None, None, None, warnings

        # Resolve local file path
        local_path = self._resolve_local_file(file_path_str)
        if local_path is None or not local_path.is_file():
            warnings.append(f"Document file unavailable at path: '{file_path_str}'.")
            return DocumentIntegrityStatus.DOCUMENT_UNAVAILABLE, None, None, file_path_str, warnings

        # Compute actual SHA-256
        try:
            actual_fp = compute_file_sha256(local_path)
        except Exception as exc:
            warnings.append(f"Failed to read local document file for fingerprinting: {exc}")
            return DocumentIntegrityStatus.DOCUMENT_UNAVAILABLE, None, None, str(local_path), warnings

        # Look up expected fingerprint: first check registry, then input data
        expected_fp = self.fingerprint_registry.get(source_id) or data.get("expected_fingerprint")
        if expected_fp:
            expected_fp = expected_fp.strip().lower()

        if not expected_fp:
            warnings.append(f"No ingestion fingerprint recorded for source '{source_id}'.")
            return DocumentIntegrityStatus.FINGERPRINT_MISSING, actual_fp, None, str(local_path), warnings

        if actual_fp == expected_fp:
            return DocumentIntegrityStatus.MATCH, actual_fp, expected_fp, str(local_path), warnings
        else:
            warnings.append(
                f"Document fingerprint mismatch: actual {actual_fp[:12]}... != expected {expected_fp[:12]}... "
                "(file has been modified since ingestion)."
            )
            return DocumentIntegrityStatus.MISMATCH, actual_fp, expected_fp, str(local_path), warnings

    def _assess_freshness(
        self, data: dict[str, Any], resolved_meta: Optional[SourceMetadata], ref_date: date
    ) -> tuple[FreshnessStatus, Optional[int], Optional[int], list[str]]:
        """Calculate acquisition age and independent source verification freshness."""
        warnings: list[str] = []

        # 1. Acquisition Age (from downloaded_date)
        raw_downloaded = data.get("downloaded_date") or (
            resolved_meta.downloaded_date if resolved_meta else None
        )
        downloaded_date = self._parse_date_safe(raw_downloaded)

        acq_age: Optional[int] = None
        if downloaded_date is None:
            warnings.append("Missing download date: acquisition age is undetermined.")
        else:
            delta = (ref_date - downloaded_date).days
            if delta < 0:
                warnings.append(
                    f"Future download date detected: '{downloaded_date}' is after reference date '{ref_date}'."
                )
                acq_age = 0
            else:
                acq_age = delta

        # 2. Source Verification Age (from last_verified_at)
        raw_verified = data.get("last_verified_at")
        verified_date = self._parse_date_safe(raw_verified)

        if verified_date is None:
            warnings.append(
                "Missing independent source verification timestamp: source freshness is UNKNOWN."
            )
            return FreshnessStatus.UNKNOWN, acq_age, None, warnings

        ver_delta = (ref_date - verified_date).days
        ver_age: int
        if ver_delta < 0:
            warnings.append(
                f"Future source verification date detected: '{verified_date}' is after reference date '{ref_date}'."
            )
            ver_age = 0
            status = FreshnessStatus.FRESH
        else:
            ver_age = ver_delta
            if ver_age <= self.config.fresh_threshold_days:
                status = FreshnessStatus.FRESH
            elif ver_age <= self.config.stale_threshold_days:
                status = FreshnessStatus.AGING
                warnings.append(
                    f"Source verification is aging ({ver_age} days old; threshold {self.config.fresh_threshold_days} days)."
                )
            else:
                status = FreshnessStatus.STALE
                warnings.append(
                    f"Source verification is stale ({ver_age} days old; exceeds {self.config.stale_threshold_days} days)."
                )

        return status, acq_age, ver_age, warnings

    def _resolve_local_file(self, file_path_str: str) -> Optional[Path]:
        """Resolve a file path string to an existing Path on disk if possible."""
        p = Path(file_path_str)
        if p.is_file():
            return p.resolve()

        # Try relative to project root
        proj_p = (_PROJECT_ROOT / file_path_str).resolve()
        if proj_p.is_file():
            return proj_p

        return None

    def _normalize_path(self, path_str: str) -> str:
        """Canonicalize path to relative forward-slash POSIX representation."""
        return str(PurePosixPath(Path(path_str))).lstrip("/")

    def _parse_date_safe(self, val: Any) -> Optional[date]:
        """Safely parse date objects, datetime objects, and ISO date strings."""
        if val is None:
            return None
        if isinstance(val, date) and not isinstance(val, datetime):
            return val
        if isinstance(val, datetime):
            if val.tzinfo is not None:
                val = val.astimezone(timezone.utc)
            return val.date()

        if not isinstance(val, str):
            return None

        val_str = val.strip()
        if not val_str:
            return None

        for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
            try:
                if fmt == "%Y-%m-%d":
                    return date.fromisoformat(val_str.split("T")[0])
                elif fmt == "%Y-%m":
                    parts = val_str.split("-")
                    if len(parts) == 2 and 1 <= int(parts[1]) <= 12:
                        return date(int(parts[0]), int(parts[1]), 1)
                elif fmt == "%Y":
                    if len(val_str) == 4 and val_str.isdigit():
                        return date(int(val_str), 1, 1)
            except (ValueError, TypeError):
                continue

        # Try ISO datetime format
        try:
            dt = datetime.fromisoformat(val_str.replace("Z", "+00:00"))
            return dt.date()
        except (ValueError, TypeError):
            pass

        return None

    def _build_explanation(
        self,
        source_id: str,
        evidence_id: Optional[str],
        chunk_id: Optional[str],
        identity_status: SourceIdentityStatus,
        traceability_status: TraceabilityStatus,
        integrity_status: DocumentIntegrityStatus,
        freshness_status: FreshnessStatus,
        acq_age: Optional[int],
        ver_age: Optional[int],
        warnings: list[str],
    ) -> str:
        """Construct narrative explanation of provenance audit results."""
        sid_str = source_id or "[Unspecified Source]"
        eid_str = f", evidence '{evidence_id}'" if evidence_id else ""
        cid_str = f", chunk '{chunk_id}'" if chunk_id else ""

        acq_str = f"{acq_age} days" if acq_age is not None else "unknown"
        ver_str = f"{ver_age} days" if ver_age is not None else "no verification record"

        warn_summary = f" {len(warnings)} issue(s) noted." if warnings else " No provenance issues detected."

        return (
            f"Provenance audit for source '{sid_str}'{eid_str}{cid_str}: "
            f"Identity: {identity_status.value}; Traceability: {traceability_status.value}; "
            f"Document integrity: {integrity_status.value}; Freshness: {freshness_status.value} "
            f"(verification age: {ver_str}; acquisition age: {acq_str}).{warn_summary}"
        )


# ── Process Singleton & Convenience Functions ─────────────────────────────────

_PROVENANCE_VALIDATOR_SINGLETON: Optional[ProvenanceValidator] = None


def get_provenance_validator(
    config: Optional[ProvenanceValidationConfig] = None,
    sources_catalog: Optional[Mapping[str, SourceMetadata]] = None,
    fingerprint_registry: Optional[DocumentFingerprintRegistry] = None,
) -> ProvenanceValidator:
    """Retrieve or initialize the process-level ProvenanceValidator singleton."""
    global _PROVENANCE_VALIDATOR_SINGLETON
    if (
        _PROVENANCE_VALIDATOR_SINGLETON is None
        or config is not None
        or sources_catalog is not None
        or fingerprint_registry is not None
    ):
        _PROVENANCE_VALIDATOR_SINGLETON = ProvenanceValidator(
            config=config,
            sources_catalog=sources_catalog,
            fingerprint_registry=fingerprint_registry,
        )
    return _PROVENANCE_VALIDATOR_SINGLETON


def validate_provenance(
    evidence: Any,
    *,
    config: Optional[ProvenanceValidationConfig] = None,
    sources_catalog: Optional[Mapping[str, SourceMetadata]] = None,
    fingerprint_registry: Optional[DocumentFingerprintRegistry] = None,
) -> ProvenanceValidationResult:
    """
    Validate source identity, traceability, document integrity, and freshness for a single evidence item.

    Parameters
    ----------
    evidence             : Evidence item, RankedEvidence, Chunk, dict, or source_id string.
    config               : Optional ProvenanceValidationConfig.
    sources_catalog      : Optional source metadata mapping.
    fingerprint_registry : Optional DocumentFingerprintRegistry.

    Returns
    -------
    ProvenanceValidationResult : Complete provenance audit outcome.
    """
    validator = (
        get_provenance_validator(config, sources_catalog, fingerprint_registry)
        if config is None and sources_catalog is None and fingerprint_registry is None
        else ProvenanceValidator(config, sources_catalog, fingerprint_registry)
    )
    return validator.validate(evidence)


def validate_provenance_batch(
    evidence_list: Sequence[Any],
    *,
    config: Optional[ProvenanceValidationConfig] = None,
    sources_catalog: Optional[Mapping[str, SourceMetadata]] = None,
    fingerprint_registry: Optional[DocumentFingerprintRegistry] = None,
) -> list[ProvenanceValidationResult]:
    """
    Validate a sequence of evidence items, preserving input order.

    Parameters
    ----------
    evidence_list        : Sequence of evidence items or metadata records.
    config               : Optional ProvenanceValidationConfig.
    sources_catalog      : Optional source metadata mapping.
    fingerprint_registry : Optional DocumentFingerprintRegistry.

    Returns
    -------
    list[ProvenanceValidationResult] : Provenance audit outcomes in matching order.
    """
    validator = (
        get_provenance_validator(config, sources_catalog, fingerprint_registry)
        if config is None and sources_catalog is None and fingerprint_registry is None
        else ProvenanceValidator(config, sources_catalog, fingerprint_registry)
    )
    return validator.validate_batch(evidence_list)
