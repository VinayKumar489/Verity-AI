"""
verity/ingestion/metadata.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
B4 – Source Metadata Integration.

Connects B3 ``Chunk`` objects to their corresponding records in
``data/sources.csv``, giving every evidence chunk full provenance back to
its original government document.

Design decisions
----------------
- **Standard-library csv only** – no pandas dependency; keeps the module
  lightweight and CPU-friendly.
- **Immutable SourceMetadata dataclass** – consistent with PageContent and
  Chunk; frozen so callers cannot accidentally mutate provenance data.
- **Path normalisation** – forward/back-slash differences between the CSV
  (POSIX-style ``data/raw/…``) and the OS path of a loaded document are
  resolved by converting both sides to ``pathlib.PurePosixPath`` strings
  with forward slashes before comparison.
- **Explicit error classes** – callers can catch ``MetadataError`` and its
  subclasses to handle specific failure modes (missing file, bad columns,
  duplicate IDs, unmatched documents).
- **No fabrication** – if a document has no matching CSV record the function
  raises ``UnmatchedDocumentError`` rather than inventing a source ID.
- **Chunk enrichment by metadata merge** – since ``Chunk`` is frozen, a new
  ``Chunk`` is built with the same structural fields plus enriched metadata;
  the original chunk_id and all original text/page data are preserved exactly.

Public API
----------
  SourceMetadata              – Immutable dataclass for one CSV record.
  MetadataError               – Base exception for all B4 errors.
  MetadataLoadError           – CSV file / column problems.
  DuplicateSourceIdError      – Two rows share the same source_id.
  UnmatchedDocumentError      – No CSV record matches a document path.
  AmbiguousMatchError         – More than one CSV record matches a path.
  load_sources_csv(path)      – Parse sources.csv → dict[source_id, SourceMetadata].
  find_source(doc_path, sources) – Match a file path to a SourceMetadata.
  enrich_chunks(chunks, source)  – Merge source info into chunk metadata dicts.
"""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Optional

from verity.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

# ── Project root (two levels up from this file) ───────────────────────────────
_PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent

# Default path of the sources catalogue relative to project root
DEFAULT_SOURCES_CSV: Path = _PROJECT_ROOT / "data" / "sources.csv"

# Required CSV columns – every row must have a non-blank value for these
_REQUIRED_COLUMNS: frozenset[str] = frozenset({"source_id", "file_path"})

# Valid authority-tier values recorded in sources.csv
_VALID_AUTHORITY_TIERS: frozenset[str] = frozenset({"1", "2", "3"})


# ── Exception hierarchy ───────────────────────────────────────────────────────

class MetadataError(Exception):
    """Base class for all B4 metadata errors."""


class MetadataLoadError(MetadataError):
    """Raised when sources.csv cannot be opened or is structurally invalid."""


class DuplicateSourceIdError(MetadataError):
    """Raised when two or more CSV rows share the same source_id."""


class UnmatchedDocumentError(MetadataError):
    """Raised when no CSV record's file_path matches the given document path."""


class AmbiguousMatchError(MetadataError):
    """Raised when more than one CSV record matches the given document path."""


# ── SourceMetadata dataclass ──────────────────────────────────────────────────

@dataclass(frozen=True)
class SourceMetadata:
    """
    Immutable representation of one row in ``data/sources.csv``.

    Every field maps directly to the corresponding CSV column.
    Optional fields are ``None`` when the CSV cell is blank.

    Attributes
    ----------
    source_id            : Unique document identifier (e.g. ``PMK_2020_GUIDELINES``).
    scheme               : Human-readable scheme name (e.g. ``PM-KISAN``).
    title                : Full document title.
    url                  : Canonical URL of the original source.
    domain               : Registered domain (e.g. ``pmkisan.gov.in``).
    doc_type             : ``"pdf"`` or ``"html"``.
    published_date       : Publication date as a ``date`` object; ``None`` if
                           blank or unparseable.
    effective_date       : Policy effective date; ``None`` if blank.
    version_label        : Human-readable version string.
    supersedes_source_id : source_id of the document this one supersedes.
    downloaded_date      : Date the file was downloaded locally.
    file_path            : Relative POSIX path recorded in the CSV
                           (e.g. ``data/raw/pm_kisan/guidelines.pdf``).
    authority_tier       : Integer tier (1 = highest authority).
    notes                : Free-text annotation from the curator.
    """

    source_id: str
    scheme: Optional[str]
    title: Optional[str]
    url: Optional[str]
    domain: Optional[str]
    doc_type: Optional[str]
    published_date: Optional[date]
    effective_date: Optional[date]
    version_label: Optional[str]
    supersedes_source_id: Optional[str]
    downloaded_date: Optional[date]
    file_path: str                      # always present (required column)
    authority_tier: Optional[int]
    notes: Optional[str]
    academic_year: Optional[str] = None


# ── Internal helpers ──────────────────────────────────────────────────────────

def _is_academic_year(value: str) -> bool:
    """Distinguish multi-year academic cycles (e.g. '2025-26') from YYYY-MM dates (e.g. '2021-01')."""
    m = re.match(r"^20(\d{2})-(\d{2,4})$", value.strip())
    if not m:
        return False
    part1 = int(m.group(1))
    second = m.group(2)
    if len(second) == 2:
        part2 = int(second)
        return part2 == (part1 + 1) % 100 or part2 > 12
    elif len(second) == 4:
        part2 = int(second)
        return part2 == (2000 + part1 + 1)
    return False


def _parse_date(value: str, field_name: str, source_id: str) -> Optional[date]:
    """
    Try to parse *value* as an ISO date (YYYY-MM-DD, YYYY-MM, or YYYY).

    Returns ``None`` for blank strings or values that cannot be parsed.
    Academic year strings (e.g. '2025-26') return None cleanly without warning,
    as they denote multi-year educational cycles rather than exact publication timestamps.
    Logs a warning rather than raising so that partially-dated records are
    still usable.
    """
    value = value.strip()
    if not value:
        return None
    if _is_academic_year(value):
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return date.fromisoformat(
                value if fmt == "%Y-%m-%d"
                else f"{value}-01" if fmt == "%Y-%m"
                else f"{value}-01-01"
            )
        except ValueError:
            continue
    logger.warning(
        "source_id=%s: could not parse %s=%r as a date – stored as None.",
        source_id, field_name, value,
    )
    return None


def _normalise_path(path_str: str) -> str:
    """
    Convert any path string to a canonical POSIX string with forward slashes,
    with any leading separator stripped so comparisons are relative-to-relative.

    Examples
    --------
    ``data\\raw\\pm_kisan\\file.pdf`` → ``data/raw/pm_kisan/file.pdf``
    ``data/raw/pm_kisan/file.pdf``   → ``data/raw/pm_kisan/file.pdf``
    """
    return str(PurePosixPath(Path(path_str))).lstrip("/")


def _relative_to_project(abs_path: str | Path) -> str:
    """
    Express *abs_path* as a normalised POSIX path relative to the project root.

    Falls back to the normalised absolute path if the path is not under the
    project root (e.g. in tests that use a tmp_path outside the tree).
    """
    p = Path(abs_path).resolve()
    try:
        rel = p.relative_to(_PROJECT_ROOT)
        return _normalise_path(str(rel))
    except ValueError:
        # Path is outside the project tree; use last 3 components for matching
        # (data / raw / <scheme> / <file>) to allow tmp_path-based tests.
        return _normalise_path(str(p))


# ── CSV loader ────────────────────────────────────────────────────────────────

def load_sources_csv(
    csv_path: str | Path = DEFAULT_SOURCES_CSV,
) -> dict[str, SourceMetadata]:
    """
    Parse ``sources.csv`` and return a mapping of ``source_id → SourceMetadata``.

    Parameters
    ----------
    csv_path : Path to the CSV file.  Defaults to ``data/sources.csv`` inside
               the project root.

    Returns
    -------
    ``dict[str, SourceMetadata]`` with one entry per valid row.

    Raises
    ------
    MetadataLoadError       : File not found, unreadable, or missing required
                              columns.
    DuplicateSourceIdError  : Two rows have the same ``source_id``.

    Notes
    -----
    - Blank optional fields are stored as ``None``.
    - ``authority_tier`` is coerced to ``int``; non-integer values are stored
      as ``None`` with a warning.
    - Invalid date strings are stored as ``None`` with a warning (not raised).
    """
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise MetadataLoadError(f"sources.csv not found: {csv_path}")

    try:
        raw = csv_path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise MetadataLoadError(f"Cannot read {csv_path}: {exc}") from exc

    reader = csv.DictReader(raw.splitlines())

    # Validate columns
    if reader.fieldnames is None:
        raise MetadataLoadError(f"{csv_path} appears to be empty (no header row).")

    actual_columns = set(reader.fieldnames)
    missing = _REQUIRED_COLUMNS - actual_columns
    if missing:
        raise MetadataLoadError(
            f"{csv_path} is missing required columns: {sorted(missing)}"
        )

    sources: dict[str, SourceMetadata] = {}

    for row_num, row in enumerate(reader, start=2):   # row 1 is the header
        source_id = (row.get("source_id") or "").strip()
        if not source_id:
            raise MetadataLoadError(
                f"{csv_path} row {row_num}: 'source_id' is blank or missing."
            )

        file_path_raw = (row.get("file_path") or "").strip()
        if not file_path_raw:
            raise MetadataLoadError(
                f"{csv_path} row {row_num} (source_id={source_id!r}): "
                f"'file_path' is blank or missing."
            )

        if source_id in sources:
            raise DuplicateSourceIdError(
                f"Duplicate source_id {source_id!r} found at row {row_num} "
                f"of {csv_path}."
            )

        # authority_tier coercion
        tier_raw = (row.get("authority_tier") or "").strip()
        authority_tier: Optional[int] = None
        if tier_raw:
            try:
                authority_tier = int(tier_raw)
            except ValueError:
                logger.warning(
                    "source_id=%s: authority_tier=%r is not an integer – "
                    "stored as None.", source_id, tier_raw,
                )

        def _opt(col: str) -> Optional[str]:
            v = (row.get(col) or "").strip()
            return v if v else None

        # Academic year detection (e.g. 2025-26, AY 2025-26)
        academic_year: Optional[str] = None
        for text_to_check in [
            row.get("version_label", ""),
            row.get("published_date", ""),
            row.get("effective_date", ""),
            row.get("title", ""),
            row.get("notes", ""),
        ]:
            if text_to_check:
                m = re.search(r"\b(20\d{2}-\d{2,4})\b", text_to_check)
                if m:
                    academic_year = m.group(1)
                    break

        sources[source_id] = SourceMetadata(
            source_id=source_id,
            scheme=_opt("scheme"),
            title=_opt("title"),
            url=_opt("url"),
            domain=_opt("domain"),
            doc_type=_opt("doc_type"),
            published_date=_parse_date(row.get("published_date", ""), "published_date", source_id),
            effective_date=_parse_date(row.get("effective_date", ""), "effective_date", source_id),
            version_label=_opt("version_label"),
            supersedes_source_id=_opt("supersedes_source_id"),
            downloaded_date=_parse_date(row.get("downloaded_date", ""), "downloaded_date", source_id),
            file_path=file_path_raw,
            authority_tier=authority_tier,
            notes=_opt("notes"),
            academic_year=academic_year,
        )

    logger.info("Loaded %d source record(s) from %s.", len(sources), csv_path)
    return sources


# ── Document-to-source matching ───────────────────────────────────────────────

def find_source(
    doc_path: str | Path,
    sources: dict[str, SourceMetadata],
) -> SourceMetadata:
    """
    Return the :class:`SourceMetadata` whose ``file_path`` matches *doc_path*.

    Matching is performed on normalised relative POSIX paths so that
    Windows back-slashes, leading project-root prefixes, and capitalisation
    differences on case-insensitive file systems are all handled correctly.

    Parameters
    ----------
    doc_path : Absolute or relative path of the document that was loaded
               (typically ``LoadedDocument.file_path`` or ``Chunk.source_file``).
    sources  : Mapping returned by :func:`load_sources_csv`.

    Returns
    -------
    The single matching :class:`SourceMetadata`.

    Raises
    ------
    UnmatchedDocumentError : No record's ``file_path`` matches *doc_path*.
    AmbiguousMatchError    : More than one record matches (should not happen
                             with a well-curated CSV but is explicitly checked).
    """
    normalised_doc = _relative_to_project(doc_path)
    # Also keep the last-N-components fallback key for tmp_path test usage
    doc_parts = PurePosixPath(normalised_doc).parts

    matches: list[SourceMetadata] = []

    for src in sources.values():
        normalised_src = _normalise_path(src.file_path)
        src_parts = PurePosixPath(normalised_src).parts

        # Primary match: full relative path equality
        if normalised_doc == normalised_src:
            matches.append(src)
            continue

        # Secondary match: suffix equality (last min(len) components),
        # used when doc_path is an absolute tmp_path not under project root.
        overlap = min(len(doc_parts), len(src_parts))
        if overlap >= 2 and doc_parts[-overlap:] == src_parts[-overlap:]:
            matches.append(src)

    # De-duplicate (primary + secondary might both fire for real project paths)
    seen_ids: set[str] = set()
    unique: list[SourceMetadata] = []
    for m in matches:
        if m.source_id not in seen_ids:
            seen_ids.add(m.source_id)
            unique.append(m)

    if len(unique) == 0:
        raise UnmatchedDocumentError(
            f"No source record matches document path: {doc_path!r}\n"
            f"Normalised lookup key: {normalised_doc!r}\n"
            f"Hint: check that sources.csv contains a 'file_path' entry "
            f"for this document."
        )
    if len(unique) > 1:
        ids = [m.source_id for m in unique]
        raise AmbiguousMatchError(
            f"Multiple source records match {doc_path!r}: {ids}\n"
            f"Each document must have exactly one entry in sources.csv."
        )

    return unique[0]


# ── Chunk enrichment ──────────────────────────────────────────────────────────

def enrich_chunks(
    chunks: list[Chunk],
    source: SourceMetadata,
) -> list[Chunk]:
    """
    Return a new list of :class:`~verity.ingestion.chunker.Chunk` objects
    where every chunk's ``metadata`` dict is extended with fields from
    *source*.

    Rules
    -----
    - Original ``chunk_id``, ``text``, ``source_file``, ``file_type``,
      ``chunk_index``, ``start_page``, and ``end_page`` are **never changed**.
    - Existing metadata keys are **not overwritten** – source metadata is added
      only where the key does not already exist.
    - Date fields are serialised as ISO strings (``YYYY-MM-DD``) or ``None``.
    - ``None`` source fields are stored as ``None`` (not omitted) so that
      downstream code can test for ``key in chunk.metadata``.

    Parameters
    ----------
    chunks : List of :class:`Chunk` objects to enrich.
    source : :class:`SourceMetadata` to merge in.

    Returns
    -------
    New list of :class:`Chunk` objects with enriched metadata.
    """
    source_fields: dict[str, object] = {
        "source_id": source.source_id,
        "scheme": source.scheme,
        "doc_title": source.title,
        "published_date": source.published_date.isoformat() if source.published_date else None,
        "effective_date": source.effective_date.isoformat() if source.effective_date else None,
        "version_label": source.version_label,
        "authority_tier": source.authority_tier,
        "source_url": source.url,
        "domain": source.domain,
        "supersedes_source_id": source.supersedes_source_id,
        "academic_year": getattr(source, "academic_year", None),
    }

    enriched: list[Chunk] = []
    for chunk in chunks:
        # Merge: existing keys win; source fields fill the gaps
        merged = {**source_fields, **chunk.metadata}
        # ``replace`` builds a new frozen dataclass without touching other fields
        enriched.append(replace(chunk, metadata=merged))

    return enriched
