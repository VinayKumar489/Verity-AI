"""
tests/test_metadata.py
~~~~~~~~~~~~~~~~~~~~~~
Comprehensive test suite for B4 – Source Metadata Integration.

Coverage
--------
1.  Successful CSV loading – basic round-trip
2.  Missing CSV file                              → MetadataLoadError
3.  Missing required column (source_id)           → MetadataLoadError
4.  Missing required column (file_path)           → MetadataLoadError
5.  Duplicate source IDs                          → DuplicateSourceIdError
6.  Blank optional fields stored as None
7.  Invalid authority_tier stored as None (no raise)
8.  Exact file-path matching                      → correct SourceMetadata
9.  Windows back-slash normalisation              → same record found
10. Unmatched document path                       → UnmatchedDocumentError
11. Ambiguous match (two rows, same file_path)    → AmbiguousMatchError
12. enrich_chunks – source fields added to metadata
13. Original chunk_id preserved after enrichment
14. Original text preserved after enrichment
15. Page numbers (start_page / end_page) preserved
16. None source fields stored as None in metadata (not omitted)
17. Deterministic enrichment – two calls produce equal results
18. Package-level imports – all B4 symbols importable from verity.ingestion
19. B1/B2/B3 package-level exports still present (regression guard)
20. Academic-year date string ("2025-26") parsed as None with no raise
21. Year-only date string ("2022") parsed as Jan 1 of that year
22. Year-month date string ("2022-04") parsed as Apr 1 of that year
23. load_sources_csv accepts str path as well as Path
24. find_source works with str path as well as Path
25. Empty CSV (header only) returns empty dict
26. enrich_chunks does not overwrite pre-existing metadata keys
"""

from __future__ import annotations

import csv
import textwrap
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from verity.ingestion import (
    # B4 symbols
    AmbiguousMatchError,
    Chunk,
    DuplicateSourceIdError,
    MetadataError,
    MetadataLoadError,
    SourceMetadata,
    UnmatchedDocumentError,
    enrich_chunks,
    find_source,
    load_sources_csv,
    # B1 symbols (regression guard)
    LoadedDocument,
    PageContent,
    load_document,
    load_html,
    load_pdf,
    # B2 symbols (regression guard)
    clean_document,
    clean_text,
    normalize_unicode,
    remove_control_characters,
    normalize_whitespace,
    # B3 symbols (regression guard)
    chunk_document,
    chunk_text,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
)

# ── Shared CSV header matching sources.csv exactly ───────────────────────────

_HEADER = [
    "source_id", "scheme", "title", "url", "domain", "doc_type",
    "published_date", "effective_date", "version_label",
    "supersedes_source_id", "downloaded_date", "file_path",
    "authority_tier", "notes",
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def _write_csv(tmp_path: Path, rows: list[dict[str, str]],
               header: list[str] | None = None) -> Path:
    """Write a temporary CSV file and return its Path."""
    header = header if header is not None else _HEADER
    csv_file = tmp_path / "sources.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return csv_file


def _base_row(**overrides: str) -> dict[str, str]:
    """Return a minimal valid CSV row (all optional fields blank by default)."""
    defaults: dict[str, str] = {
        "source_id": "TEST_DOC_001",
        "scheme": "Test Scheme",
        "title": "Test Document",
        "url": "https://example.gov.in/doc.pdf",
        "domain": "example.gov.in",
        "doc_type": "pdf",
        "published_date": "2023-04-01",
        "effective_date": "2023-04-01",
        "version_label": "v1.0",
        "supersedes_source_id": "",
        "downloaded_date": "2024-01-10",
        "file_path": "data/raw/test/TEST_DOC_001.pdf",
        "authority_tier": "1",
        "notes": "",
    }
    defaults.update(overrides)
    return defaults


def _make_chunk(**overrides: Any) -> Chunk:
    """Return a minimal synthetic Chunk suitable for enrichment tests."""
    defaults: dict[str, Any] = {
        "chunk_id": "chunk-001",
        "text": "Some government scheme text.",
        "source_file": "data/raw/test/TEST_DOC_001.pdf",
        "file_type": "pdf",
        "start_page": 1,
        "end_page": 1,
        "chunk_index": 0,
        "metadata": {},
    }
    defaults.update(overrides)
    return Chunk(**defaults)


def _make_source(**overrides: Any) -> SourceMetadata:
    """Return a minimal synthetic SourceMetadata."""
    defaults: dict[str, Any] = {
        "source_id": "TEST_DOC_001",
        "scheme": "Test Scheme",
        "title": "Test Document Title",
        "url": "https://example.gov.in/doc.pdf",
        "domain": "example.gov.in",
        "doc_type": "pdf",
        "published_date": date(2023, 4, 1),
        "effective_date": date(2023, 4, 1),
        "version_label": "v1.0",
        "supersedes_source_id": None,
        "downloaded_date": date(2024, 1, 10),
        "file_path": "data/raw/test/TEST_DOC_001.pdf",
        "authority_tier": 1,
        "notes": None,
    }
    defaults.update(overrides)
    return SourceMetadata(**defaults)


# ── Test 1: Successful CSV loading ───────────────────────────────────────────

class TestLoadSourcesCsvSuccess:
    def test_returns_dict_with_correct_key(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row()])
        sources = load_sources_csv(csv_file)
        assert "TEST_DOC_001" in sources

    def test_source_id_field(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row()])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.source_id == "TEST_DOC_001"

    def test_scheme_field(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(scheme="PM-KISAN")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.scheme == "PM-KISAN"

    def test_title_field(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(title="Official Guidelines")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.title == "Official Guidelines"

    def test_authority_tier_integer(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(authority_tier="2")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.authority_tier == 2

    def test_published_date_parsed(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(published_date="2022-07-15")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.published_date == date(2022, 7, 15)

    def test_file_path_stored_verbatim(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(file_path="data/raw/test/doc.pdf")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.file_path == "data/raw/test/doc.pdf"

    def test_multiple_rows(self, tmp_path: Path) -> None:
        rows = [
            _base_row(source_id="DOC_A", file_path="data/raw/a.pdf"),
            _base_row(source_id="DOC_B", file_path="data/raw/b.pdf"),
        ]
        sources = load_sources_csv(_write_csv(tmp_path, rows))
        assert set(sources.keys()) == {"DOC_A", "DOC_B"}

    def test_supersedes_source_id_stored(self, tmp_path: Path) -> None:
        rows = [
            _base_row(source_id="OLD", file_path="data/raw/old.pdf"),
            _base_row(source_id="NEW", file_path="data/raw/new.pdf",
                      supersedes_source_id="OLD"),
        ]
        sources = load_sources_csv(_write_csv(tmp_path, rows))
        assert sources["NEW"].supersedes_source_id == "OLD"

    def test_accepts_str_path(self, tmp_path: Path) -> None:
        """Test 23 – load_sources_csv accepts a str path."""
        csv_file = _write_csv(tmp_path, [_base_row()])
        sources = load_sources_csv(str(csv_file))
        assert len(sources) == 1


# ── Test 2 / 3 / 4: Error conditions ─────────────────────────────────────────

class TestLoadSourcesCsvErrors:
    def test_missing_file_raises_metadata_load_error(self, tmp_path: Path) -> None:
        """Test 2 – non-existent file raises MetadataLoadError."""
        with pytest.raises(MetadataLoadError, match="not found"):
            load_sources_csv(tmp_path / "nonexistent.csv")

    def test_missing_source_id_column_raises(self, tmp_path: Path) -> None:
        """Test 3 – CSV without source_id column raises MetadataLoadError."""
        bad_header = [c for c in _HEADER if c != "source_id"]
        row = {k: v for k, v in _base_row().items() if k != "source_id"}
        with pytest.raises(MetadataLoadError, match="source_id"):
            load_sources_csv(_write_csv(tmp_path, [row], header=bad_header))

    def test_missing_file_path_column_raises(self, tmp_path: Path) -> None:
        """Test 4 – CSV without file_path column raises MetadataLoadError."""
        bad_header = [c for c in _HEADER if c != "file_path"]
        row = {k: v for k, v in _base_row().items() if k != "file_path"}
        with pytest.raises(MetadataLoadError, match="file_path"):
            load_sources_csv(_write_csv(tmp_path, [row], header=bad_header))

    def test_duplicate_source_id_raises(self, tmp_path: Path) -> None:
        """Test 5 – two rows with the same source_id raise DuplicateSourceIdError."""
        rows = [
            _base_row(source_id="DUPE", file_path="data/raw/a.pdf"),
            _base_row(source_id="DUPE", file_path="data/raw/b.pdf"),
        ]
        with pytest.raises(DuplicateSourceIdError, match="DUPE"):
            load_sources_csv(_write_csv(tmp_path, rows))

    def test_duplicate_source_id_is_subclass_of_metadata_error(self, tmp_path: Path) -> None:
        rows = [
            _base_row(source_id="DUPE", file_path="data/raw/a.pdf"),
            _base_row(source_id="DUPE", file_path="data/raw/b.pdf"),
        ]
        with pytest.raises(MetadataError):
            load_sources_csv(_write_csv(tmp_path, rows))


# ── Test 6: Blank optional fields stored as None ─────────────────────────────

class TestBlankOptionalFields:
    def test_blank_scheme_is_none(self, tmp_path: Path) -> None:
        """Test 6 – blank optional fields stored as None."""
        csv_file = _write_csv(tmp_path, [_base_row(scheme="")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.scheme is None

    def test_blank_title_is_none(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(title="")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.title is None

    def test_blank_published_date_is_none(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(published_date="")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.published_date is None

    def test_blank_notes_is_none(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(notes="")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.notes is None

    def test_blank_supersedes_is_none(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(supersedes_source_id="")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.supersedes_source_id is None

    def test_blank_url_is_none(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(url="")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.url is None


# ── Test 7: Invalid authority_tier stored as None ────────────────────────────

class TestInvalidAuthorityTier:
    def test_non_integer_tier_stored_as_none(self, tmp_path: Path) -> None:
        """Test 7 – non-integer authority_tier stored as None, no exception."""
        csv_file = _write_csv(tmp_path, [_base_row(authority_tier="HIGH")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.authority_tier is None

    def test_blank_tier_stored_as_none(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(authority_tier="")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.authority_tier is None


# ── Tests 8 / 9 / 10 / 11: find_source ──────────────────────────────────────

class TestFindSource:
    def _sources_with_path(self, tmp_path: Path,
                           file_path: str) -> dict[str, SourceMetadata]:
        csv_file = _write_csv(tmp_path, [_base_row(file_path=file_path)])
        return load_sources_csv(csv_file)

    def test_exact_posix_match(self, tmp_path: Path) -> None:
        """Test 8 – exact POSIX relative path finds the correct record."""
        sources = self._sources_with_path(tmp_path, "data/raw/test/doc.pdf")
        result = find_source("data/raw/test/doc.pdf", sources)
        assert result.source_id == "TEST_DOC_001"

    def test_windows_backslash_normalised(self, tmp_path: Path) -> None:
        """Test 9 – Windows backslash path is normalised before comparison."""
        sources = self._sources_with_path(tmp_path, "data/raw/test/doc.pdf")
        result = find_source(r"data\raw\test\doc.pdf", sources)
        assert result.source_id == "TEST_DOC_001"

    def test_unmatched_raises(self, tmp_path: Path) -> None:
        """Test 10 – unrecognised path raises UnmatchedDocumentError."""
        sources = self._sources_with_path(tmp_path, "data/raw/test/doc.pdf")
        with pytest.raises(UnmatchedDocumentError):
            find_source("data/raw/other/completely_different.pdf", sources)

    def test_ambiguous_raises(self, tmp_path: Path) -> None:
        """Test 11 – two records with identical file_path raise AmbiguousMatchError."""
        rows = [
            _base_row(source_id="DOC_A", file_path="data/raw/shared.pdf"),
            _base_row(source_id="DOC_B", file_path="data/raw/shared.pdf"),
        ]
        sources = load_sources_csv(_write_csv(tmp_path, rows))
        with pytest.raises(AmbiguousMatchError):
            find_source("data/raw/shared.pdf", sources)

    def test_unmatched_is_subclass_of_metadata_error(self, tmp_path: Path) -> None:
        sources = self._sources_with_path(tmp_path, "data/raw/test/doc.pdf")
        with pytest.raises(MetadataError):
            find_source("data/raw/nowhere.pdf", sources)

    def test_accepts_str_path(self, tmp_path: Path) -> None:
        """Test 24 – find_source accepts a str path."""
        sources = self._sources_with_path(tmp_path, "data/raw/test/doc.pdf")
        result = find_source(str("data/raw/test/doc.pdf"), sources)
        assert result.source_id == "TEST_DOC_001"


# ── Tests 12–17: enrich_chunks ───────────────────────────────────────────────

class TestEnrichChunks:
    def test_source_id_added_to_metadata(self) -> None:
        """Test 12 – source fields appear in enriched chunk metadata."""
        source = _make_source(source_id="MY_SRC")
        chunk = _make_chunk()
        (enriched,) = enrich_chunks([chunk], source)
        assert enriched.metadata["source_id"] == "MY_SRC"

    def test_chunk_id_preserved(self) -> None:
        """Test 13 – chunk_id is unchanged after enrichment."""
        source = _make_source()
        chunk = _make_chunk(chunk_id="original-id")
        (enriched,) = enrich_chunks([chunk], source)
        assert enriched.chunk_id == "original-id"

    def test_text_preserved(self) -> None:
        """Test 14 – text is unchanged after enrichment."""
        source = _make_source()
        original_text = "Scheme benefit amount is ₹6000 per year."
        chunk = _make_chunk(text=original_text)
        (enriched,) = enrich_chunks([chunk], source)
        assert enriched.text == original_text

    def test_page_numbers_preserved(self) -> None:
        """Test 15 – start_page and end_page unchanged after enrichment."""
        source = _make_source()
        chunk = _make_chunk(start_page=3, end_page=5)
        (enriched,) = enrich_chunks([chunk], source)
        assert enriched.start_page == 3
        assert enriched.end_page == 5

    def test_none_source_fields_stored_as_none(self) -> None:
        """Test 16 – None fields from source are stored as None, not omitted."""
        source = _make_source(scheme=None, supersedes_source_id=None)
        chunk = _make_chunk()
        (enriched,) = enrich_chunks([chunk], source)
        assert "scheme" in enriched.metadata
        assert enriched.metadata["scheme"] is None
        assert "supersedes_source_id" in enriched.metadata
        assert enriched.metadata["supersedes_source_id"] is None

    def test_deterministic_enrichment(self) -> None:
        """Test 17 – calling enrich_chunks twice produces identical results."""
        source = _make_source()
        chunk = _make_chunk()
        result_a = enrich_chunks([chunk], source)
        result_b = enrich_chunks([chunk], source)
        assert result_a == result_b

    def test_multiple_chunks_all_enriched(self) -> None:
        source = _make_source()
        chunks = [_make_chunk(chunk_id=f"c{i}", chunk_index=i) for i in range(5)]
        enriched = enrich_chunks(chunks, source)
        assert len(enriched) == 5
        assert all("source_id" in e.metadata for e in enriched)

    def test_original_chunk_not_mutated(self) -> None:
        """enrich_chunks must return new objects; originals are unchanged."""
        source = _make_source()
        chunk = _make_chunk(metadata={})
        enrich_chunks([chunk], source)
        assert "source_id" not in chunk.metadata  # original untouched

    def test_dates_serialised_as_iso_strings(self) -> None:
        source = _make_source(published_date=date(2023, 4, 1))
        chunk = _make_chunk()
        (enriched,) = enrich_chunks([chunk], source)
        assert enriched.metadata["published_date"] == "2023-04-01"

    def test_does_not_overwrite_existing_metadata_keys(self) -> None:
        """Test 26 – existing metadata keys are not overwritten by source fields."""
        source = _make_source(source_id="FROM_SOURCE")
        chunk = _make_chunk(metadata={"source_id": "FROM_CHUNK"})
        (enriched,) = enrich_chunks([chunk], source)
        # The chunk's own metadata key wins
        assert enriched.metadata["source_id"] == "FROM_CHUNK"

    def test_empty_chunk_list_returns_empty_list(self) -> None:
        source = _make_source()
        result = enrich_chunks([], source)
        assert result == []

    def test_scheme_added_to_metadata(self) -> None:
        source = _make_source(scheme="PM-KISAN")
        chunk = _make_chunk()
        (enriched,) = enrich_chunks([chunk], source)
        assert enriched.metadata["scheme"] == "PM-KISAN"

    def test_domain_added_to_metadata(self) -> None:
        source = _make_source(domain="pmkisan.gov.in")
        chunk = _make_chunk()
        (enriched,) = enrich_chunks([chunk], source)
        assert enriched.metadata["domain"] == "pmkisan.gov.in"

    def test_authority_tier_added_to_metadata(self) -> None:
        source = _make_source(authority_tier=1)
        chunk = _make_chunk()
        (enriched,) = enrich_chunks([chunk], source)
        assert enriched.metadata["authority_tier"] == 1

    def test_doc_title_added_to_metadata(self) -> None:
        source = _make_source(title="PM Kisan Scheme Guidelines 2020")
        chunk = _make_chunk()
        (enriched,) = enrich_chunks([chunk], source)
        assert enriched.metadata["doc_title"] == "PM Kisan Scheme Guidelines 2020"


# ── Test 18 / 19: Package-level imports ──────────────────────────────────────

class TestPackageLevelImports:
    def test_b4_symbols_importable(self) -> None:
        """Test 18 – all B4 symbols are reachable from verity.ingestion."""
        from verity.ingestion import (  # noqa: F401
            SourceMetadata, MetadataError, MetadataLoadError,
            DuplicateSourceIdError, UnmatchedDocumentError, AmbiguousMatchError,
            load_sources_csv, find_source, enrich_chunks,
        )

    def test_b1_exports_still_present(self) -> None:
        """Test 19 (B1 regression) – B1 symbols still importable."""
        from verity.ingestion import (  # noqa: F401
            LoadedDocument, PageContent, load_document, load_html, load_pdf,
        )

    def test_b2_exports_still_present(self) -> None:
        """Test 19 (B2 regression) – B2 symbols still importable."""
        from verity.ingestion import (  # noqa: F401
            clean_document, clean_text, normalize_unicode,
            remove_control_characters, normalize_whitespace,
        )

    def test_b3_exports_still_present(self) -> None:
        """Test 19 (B3 regression) – B3 symbols still importable."""
        from verity.ingestion import (  # noqa: F401
            Chunk, chunk_document, chunk_text,
            DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP,
        )


# ── Tests 20 / 21 / 22: Date parsing edge cases ──────────────────────────────

class TestDateParsing:
    def test_academic_year_date_stored_as_none(self, tmp_path: Path) -> None:
        """Test 20 – academic-year string ('2025-26') cannot be parsed → None."""
        csv_file = _write_csv(tmp_path, [_base_row(published_date="2025-26")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.published_date is None

    def test_year_only_date_parsed_as_jan_1(self, tmp_path: Path) -> None:
        """Test 21 – year-only date ('2022') → date(2022, 1, 1)."""
        csv_file = _write_csv(tmp_path, [_base_row(published_date="2022")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.published_date == date(2022, 1, 1)

    def test_year_month_date_parsed_as_first_of_month(self, tmp_path: Path) -> None:
        """Test 22 – year-month date ('2022-04') → date(2022, 4, 1)."""
        csv_file = _write_csv(tmp_path, [_base_row(published_date="2022-04")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.published_date == date(2022, 4, 1)

    def test_full_iso_date_parsed_exactly(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path, [_base_row(published_date="2023-08-15")])
        src = load_sources_csv(csv_file)["TEST_DOC_001"]
        assert src.published_date == date(2023, 8, 15)


# ── Test 25: Empty CSV ────────────────────────────────────────────────────────

class TestEmptyCsv:
    def test_header_only_csv_returns_empty_dict(self, tmp_path: Path) -> None:
        """Test 25 – CSV with only a header row returns an empty dict."""
        csv_file = _write_csv(tmp_path, [])          # no data rows
        sources = load_sources_csv(csv_file)
        assert sources == {}


# ── SourceMetadata immutability ───────────────────────────────────────────────

class TestSourceMetadataImmutability:
    def test_source_metadata_is_frozen(self) -> None:
        src = _make_source()
        with pytest.raises((AttributeError, TypeError)):
            src.source_id = "MUTATED"  # type: ignore[misc]
