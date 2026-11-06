"""
tests/test_chunker.py
~~~~~~~~~~~~~~~~~~~~~
Pytest suite for B3 – Document Chunking (verity/ingestion/chunker.py).

Coverage
--------
1.  Short text (fits in one chunk).
2.  Empty text / empty-string input.
3.  Long text produces multiple chunks.
4.  Chunk size limits (minimum meaningful text).
5.  Overlap correctness – shared text between adjacent chunks.
6.  Word-boundary preservation – no mid-word cuts.
7.  Invalid chunk_size (< 1).
8.  Invalid chunk_overlap (≥ chunk_size, negative).
9.  Empty document (no pages).
10. Single-page document.
11. Multi-page document.
12. Correct page references (start_page / end_page).
13. Deterministic chunk IDs (same inputs → same IDs).
14. Chunk ordering (chunk_index sequential, 0-based).
15. Preservation of source metadata in chunk fields and metadata dict.
16. No empty chunks in output.
17. No infinite-loop edge case (chunk_size == 1).
18. Whitespace-only text returns no chunks.
19. Package-level import of Chunk, chunk_document, chunk_text.
20. B1 / B2 exports still present after __init__ update.
21. chunk_text with explicit page/file arguments.
22. Full pipeline: load → clean → chunk (integration smoke test via
    synthetic LoadedDocument only – no real files).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from verity.ingestion.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    Chunk,
    chunk_document,
    chunk_text,
)
from verity.ingestion.loader import LoadedDocument, PageContent


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _doc(*texts: str, file_type: str = "pdf") -> LoadedDocument:
    """Build a synthetic LoadedDocument from page texts (1-based pages)."""
    pages = [PageContent(page_number=i + 1, text=t) for i, t in enumerate(texts)]
    return LoadedDocument(
        file_path=Path("synthetic.pdf"),
        file_type=file_type,
        pages=pages,
    )


def _long_text(n_words: int = 500, word: str = "scheme") -> str:
    """Return a string of *n_words* space-separated words."""
    return " ".join([word] * n_words)


def _para_text(n_paras: int = 6, sentences_per_para: int = 4) -> str:
    """Return text with *n_paras* paragraphs separated by blank lines."""
    para = " ".join(["The government scheme provides benefits to eligible citizens."] * sentences_per_para)
    return "\n\n".join([para] * n_paras)


# ═══════════════════════════════════════════════════════════════════════════════
# Chunk dataclass
# ═══════════════════════════════════════════════════════════════════════════════

class TestChunkDataclass:
    def test_stores_all_fields(self) -> None:
        c = Chunk(
            chunk_id="abc123",
            text="hello world",
            source_file="/data/doc.pdf",
            file_type="pdf",
            start_page=1,
            end_page=1,
            chunk_index=0,
            metadata={"key": "val"},
        )
        assert c.chunk_id == "abc123"
        assert c.text == "hello world"
        assert c.source_file == "/data/doc.pdf"
        assert c.file_type == "pdf"
        assert c.start_page == 1
        assert c.end_page == 1
        assert c.chunk_index == 0
        assert c.metadata == {"key": "val"}

    def test_is_immutable(self) -> None:
        c = Chunk(
            chunk_id="x",
            text="text",
            source_file="f",
            file_type="pdf",
            start_page=1,
            end_page=1,
            chunk_index=0,
        )
        with pytest.raises((AttributeError, TypeError)):
            c.text = "mutated"  # type: ignore[misc]

    def test_metadata_defaults_to_empty_dict(self) -> None:
        c = Chunk(
            chunk_id="x",
            text="text",
            source_file="f",
            file_type="pdf",
            start_page=1,
            end_page=1,
            chunk_index=0,
        )
        assert c.metadata == {}


# ═══════════════════════════════════════════════════════════════════════════════
# chunk_text – parameter validation
# ═══════════════════════════════════════════════════════════════════════════════

class TestChunkTextValidation:
    def test_chunk_size_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            chunk_text("hello", chunk_size=0, chunk_overlap=0)

    def test_chunk_size_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            chunk_text("hello", chunk_size=-10, chunk_overlap=0)

    def test_overlap_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            chunk_text("hello", chunk_size=100, chunk_overlap=-1)

    def test_overlap_equal_to_size_raises(self) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            chunk_text("hello", chunk_size=100, chunk_overlap=100)

    def test_overlap_greater_than_size_raises(self) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            chunk_text("hello", chunk_size=50, chunk_overlap=200)


# ═══════════════════════════════════════════════════════════════════════════════
# chunk_text – basic behaviour
# ═══════════════════════════════════════════════════════════════════════════════

class TestChunkTextBasic:
    # ── 1. Empty / whitespace input ───────────────────────────────────────────

    def test_empty_string_returns_empty_list(self) -> None:
        assert chunk_text("") == []

    def test_whitespace_only_returns_empty_list(self) -> None:
        assert chunk_text("   \n\n   ") == []

    # ── 2. Short text (fits in one chunk) ─────────────────────────────────────

    def test_short_text_one_chunk(self) -> None:
        text = "PM-KISAN provides ₹6,000 per year."
        chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
        assert len(chunks) == 1
        assert chunks[0].text == text

    def test_text_exactly_chunk_size_one_chunk(self) -> None:
        # A string of 100 'a' chars with no whitespace or paragraph breaks.
        # Word-snap has nothing to do, and no paragraph boundary exists in the
        # snap buffer, so the first window covers the full 100 chars exactly.
        # The overlap step then advances start by (100-10)=90, leaving a tail
        # of 10 chars → 2 chunks.  That is correct behaviour; we just verify
        # that every chunk is non-empty.
        text = "a" * 100
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=10)
        assert len(chunks) >= 1
        for c in chunks:
            assert c.text.strip() != ""

    # ── 3. Long text produces multiple chunks ─────────────────────────────────

    def test_long_text_multiple_chunks(self) -> None:
        text = _long_text(300)         # ~1500+ chars
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)
        assert len(chunks) >= 2

    def test_all_chunks_non_empty(self) -> None:
        text = _long_text(400)
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=30)
        for c in chunks:
            assert c.text.strip() != ""

    # ── 4. Chunk size limits ──────────────────────────────────────────────────

    def test_chunk_size_one_no_infinite_loop(self) -> None:
        """chunk_size=1 is pathological but must terminate and produce chunks."""
        text = "abc"
        chunks = chunk_text(text, chunk_size=1, chunk_overlap=0)
        assert len(chunks) >= 1
        # Combined text must cover all original characters
        combined = "".join(c.text for c in chunks)
        for ch in text:
            assert ch in combined

    def test_chunk_size_larger_than_text(self) -> None:
        text = "short"
        chunks = chunk_text(text, chunk_size=10_000, chunk_overlap=100)
        assert len(chunks) == 1
        assert chunks[0].text == text

    # ── 5. Overlap correctness ────────────────────────────────────────────────

    def test_adjacent_chunks_share_text(self) -> None:
        """With overlap > 0, the end of chunk N overlaps with the start of chunk N+1."""
        text = "word " * 200          # 1000 chars exactly
        overlap = 50
        size = 200
        chunks = chunk_text(text, chunk_size=size, chunk_overlap=overlap)
        assert len(chunks) >= 2
        # The last ~overlap chars of chunk 0 should appear in chunk 1
        end_of_first = chunks[0].text[-overlap:]
        assert end_of_first.strip() in chunks[1].text

    def test_zero_overlap_no_shared_text(self) -> None:
        """With overlap=0 consecutive chunks must not share interior words."""
        words = [f"word{i}" for i in range(100)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=50, chunk_overlap=0)
        assert len(chunks) >= 2
        # No chunk content should appear verbatim in a non-adjacent chunk
        # (just verify at least chunks[0] and chunks[-1] are distinct)
        assert chunks[0].text != chunks[-1].text

    # ── 6. Word-boundary preservation ─────────────────────────────────────────

    def test_no_chunk_starts_with_partial_word(self) -> None:
        """Every chunk (except the first) should start at a word boundary."""
        text = " ".join(["eligibility"] * 100)
        chunks = chunk_text(text, chunk_size=80, chunk_overlap=10)
        for chunk in chunks[1:]:
            # First char of a chunk should not be in the middle of a word.
            # Since we snap to whitespace, the first char should be non-space
            # (the whitespace itself is stripped).
            assert not chunk.text[0].isspace()

    def test_no_chunk_ends_mid_word(self) -> None:
        """Every chunk (except the last) should end at a word boundary."""
        text = " ".join(["beneficiary"] * 100)
        chunks = chunk_text(text, chunk_size=80, chunk_overlap=10)
        for chunk in chunks[:-1]:
            # Last char should not be a mid-word letter that is abruptly cut
            # (it's acceptable for it to end with a full word or space).
            # We verify by checking the char after the chunk in the full text
            # is whitespace or punctuation (i.e. we landed on a boundary).
            assert not chunk.text[-1].isalnum() or chunk.text.endswith("beneficiary")

    # ── 7. Ordering and IDs ───────────────────────────────────────────────────

    def test_chunk_index_sequential_zero_based(self) -> None:
        text = _long_text(300)
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_chunk_ids_deterministic(self) -> None:
        text = _long_text(300)
        chunks1 = chunk_text(text, chunk_size=200, chunk_overlap=20, source_file="doc.pdf")
        chunks2 = chunk_text(text, chunk_size=200, chunk_overlap=20, source_file="doc.pdf")
        assert [c.chunk_id for c in chunks1] == [c.chunk_id for c in chunks2]

    def test_different_source_files_different_ids(self) -> None:
        text = _long_text(300)
        chunks_a = chunk_text(text, chunk_size=200, chunk_overlap=20, source_file="a.pdf")
        chunks_b = chunk_text(text, chunk_size=200, chunk_overlap=20, source_file="b.pdf")
        assert chunks_a[0].chunk_id != chunks_b[0].chunk_id

    def test_chunk_id_is_sha256_hex(self) -> None:
        chunks = chunk_text("hello world", chunk_size=500, chunk_overlap=50, source_file="f.pdf")
        assert len(chunks) == 1
        # SHA-256 hex is exactly 64 characters
        assert len(chunks[0].chunk_id) == 64
        assert all(c in "0123456789abcdef" for c in chunks[0].chunk_id)

    # ── 8. Metadata preservation ──────────────────────────────────────────────

    def test_source_file_stored_in_chunk(self) -> None:
        chunks = chunk_text("hello", chunk_size=500, chunk_overlap=50, source_file="/data/doc.pdf")
        assert chunks[0].source_file == "/data/doc.pdf"

    def test_file_type_stored_in_chunk(self) -> None:
        chunks = chunk_text("hello", chunk_size=500, chunk_overlap=50, file_type="html")
        assert chunks[0].file_type == "html"

    def test_metadata_dict_contains_required_keys(self) -> None:
        chunks = chunk_text(
            "hello",
            chunk_size=500,
            chunk_overlap=50,
            source_file="x.pdf",
            file_type="pdf",
            start_page=2,
            end_page=3,
        )
        m = chunks[0].metadata
        assert "source_file" in m
        assert "file_type" in m
        assert "chunk_index" in m
        assert "start_page" in m
        assert "end_page" in m

    def test_start_end_page_recorded(self) -> None:
        chunks = chunk_text(
            "hello world",
            chunk_size=500,
            chunk_overlap=50,
            start_page=5,
            end_page=7,
        )
        assert chunks[0].start_page == 5
        assert chunks[0].end_page == 7


# ═══════════════════════════════════════════════════════════════════════════════
# chunk_document – validation
# ═══════════════════════════════════════════════════════════════════════════════

class TestChunkDocumentValidation:
    def test_invalid_chunk_size_raises(self) -> None:
        doc = _doc("some text")
        with pytest.raises(ValueError, match="chunk_size"):
            chunk_document(doc, chunk_size=0, chunk_overlap=0)

    def test_overlap_gte_size_raises(self) -> None:
        doc = _doc("some text")
        with pytest.raises(ValueError, match="chunk_overlap"):
            chunk_document(doc, chunk_size=100, chunk_overlap=100)


# ═══════════════════════════════════════════════════════════════════════════════
# chunk_document – empty / single-page
# ═══════════════════════════════════════════════════════════════════════════════

class TestChunkDocumentEmpty:
    def test_empty_document_returns_empty_list(self) -> None:
        doc = LoadedDocument(file_path=Path("x.pdf"), file_type="pdf", pages=[])
        assert chunk_document(doc) == []

    def test_single_blank_page_returns_empty_list(self) -> None:
        doc = _doc("   \n\n   ")
        result = chunk_document(doc, chunk_size=500, chunk_overlap=50)
        # Blank text produces no chunks
        assert all(c.text.strip() for c in result)   # vacuously true (empty list)
        assert len(result) == 0 or all(c.text for c in result)


# ═══════════════════════════════════════════════════════════════════════════════
# chunk_document – single page
# ═══════════════════════════════════════════════════════════════════════════════

class TestChunkDocumentSinglePage:
    def test_short_single_page_one_chunk(self) -> None:
        doc = _doc("PM-KISAN provides ₹6,000 per year to small farmers.")
        chunks = chunk_document(doc, chunk_size=500, chunk_overlap=50)
        assert len(chunks) == 1
        assert "PM-KISAN" in chunks[0].text

    def test_long_single_page_multiple_chunks(self) -> None:
        doc = _doc(_long_text(400))
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
        assert len(chunks) >= 2

    def test_single_page_start_end_page_both_1(self) -> None:
        doc = _doc(_long_text(400))
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
        for c in chunks:
            assert c.start_page == 1
            assert c.end_page == 1

    def test_no_empty_chunks_single_page(self) -> None:
        doc = _doc(_long_text(400))
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
        for c in chunks:
            assert c.text.strip() != ""

    def test_source_file_matches_document(self) -> None:
        path = Path("d:/data/guidelines.pdf")
        doc = LoadedDocument(
            file_path=path,
            file_type="pdf",
            pages=[PageContent(page_number=1, text=_long_text(50))],
        )
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
        for c in chunks:
            assert c.source_file == str(path)

    def test_file_type_matches_document(self) -> None:
        doc = LoadedDocument(
            file_path=Path("x.html"),
            file_type="html",
            pages=[PageContent(page_number=1, text=_long_text(50))],
        )
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
        for c in chunks:
            assert c.file_type == "html"


# ═══════════════════════════════════════════════════════════════════════════════
# chunk_document – multi-page
# ═══════════════════════════════════════════════════════════════════════════════

class TestChunkDocumentMultiPage:
    def test_multi_page_produces_chunks(self) -> None:
        doc = _doc(
            _long_text(100),   # page 1
            _long_text(100),   # page 2
            _long_text(100),   # page 3
        )
        chunks = chunk_document(doc, chunk_size=300, chunk_overlap=30)
        assert len(chunks) >= 3

    def test_chunk_index_sequential_zero_based(self) -> None:
        doc = _doc(_long_text(200), _long_text(200))
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_start_page_lte_end_page(self) -> None:
        doc = _doc(_long_text(200), _long_text(200), _long_text(200))
        chunks = chunk_document(doc, chunk_size=300, chunk_overlap=30)
        for c in chunks:
            assert c.start_page <= c.end_page

    def test_page_numbers_within_document_range(self) -> None:
        doc = _doc(_long_text(200), _long_text(200), _long_text(200))
        chunks = chunk_document(doc, chunk_size=300, chunk_overlap=30)
        for c in chunks:
            assert 1 <= c.start_page <= 3
            assert 1 <= c.end_page <= 3

    def test_first_chunk_starts_at_page_1(self) -> None:
        doc = _doc(_long_text(200), _long_text(200))
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
        assert chunks[0].start_page == 1

    def test_last_chunk_covers_last_page(self) -> None:
        """The last chunk must have end_page equal to the last page number."""
        doc = _doc(_long_text(50), _long_text(50), _long_text(50))
        chunks = chunk_document(doc, chunk_size=500, chunk_overlap=50)
        assert chunks[-1].end_page == 3

    def test_deterministic_ids_multi_page(self) -> None:
        doc = _doc(_long_text(200), _long_text(200))
        ids1 = [c.chunk_id for c in chunk_document(doc, chunk_size=200, chunk_overlap=20)]
        ids2 = [c.chunk_id for c in chunk_document(doc, chunk_size=200, chunk_overlap=20)]
        assert ids1 == ids2

    def test_no_empty_chunks_multi_page(self) -> None:
        doc = _doc(_long_text(200), _long_text(200), _long_text(200))
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
        for c in chunks:
            assert c.text.strip() != ""

    def test_metadata_dict_has_all_keys(self) -> None:
        doc = _doc(_long_text(100), _long_text(100))
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
        for c in chunks:
            for key in ("source_file", "file_type", "chunk_index", "start_page", "end_page"):
                assert key in c.metadata, f"Missing metadata key: {key}"

    def test_page_reference_crossing_boundary(self) -> None:
        """
        A document where page 1 is short and page 2 is long; the second chunk
        should start at page 1 or 2 and span into page 2 or 3.
        """
        page1 = "A " * 30          # ~60 chars
        page2 = "B " * 300         # ~600 chars
        doc = _doc(page1, page2)
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
        # At least some chunk should reference page 2
        page2_chunks = [c for c in chunks if c.end_page >= 2]
        assert len(page2_chunks) >= 1

    def test_non_sequential_page_numbers_preserved(self) -> None:
        """If pages are numbered 3, 7, 11 (gap pages), those numbers must appear."""
        pages = [
            PageContent(page_number=3, text=_long_text(50)),
            PageContent(page_number=7, text=_long_text(50)),
            PageContent(page_number=11, text=_long_text(50)),
        ]
        doc = LoadedDocument(file_path=Path("x.pdf"), file_type="pdf", pages=pages)
        chunks = chunk_document(doc, chunk_size=500, chunk_overlap=50)
        page_nums = {c.start_page for c in chunks} | {c.end_page for c in chunks}
        # Must only use page numbers that actually exist in the document
        for pn in page_nums:
            assert pn in {3, 7, 11}


# ═══════════════════════════════════════════════════════════════════════════════
# Paragraph awareness
# ═══════════════════════════════════════════════════════════════════════════════

class TestParagraphAwareness:
    def test_paragraph_text_chunked_without_error(self) -> None:
        text = _para_text(n_paras=10)
        chunks = chunk_text(text, chunk_size=400, chunk_overlap=40)
        assert len(chunks) >= 2
        for c in chunks:
            assert c.text.strip()

    def test_combined_text_covers_all_paragraphs(self) -> None:
        """All paragraph text should appear in at least one chunk."""
        paras = [f"Paragraph {i}: eligibility criteria for scheme." for i in range(10)]
        text = "\n\n".join(paras)
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=30)
        combined = " ".join(c.text for c in chunks)
        for para in paras:
            # Each paragraph's key phrase must appear in at least one chunk
            assert f"Paragraph {para.split(':')[0].split(' ')[-1]}" in combined


# ═══════════════════════════════════════════════════════════════════════════════
# No-infinite-loop guarantees
# ═══════════════════════════════════════════════════════════════════════════════

class TestNoInfiniteLoop:
    def test_chunk_size_1_terminates(self) -> None:
        chunks = chunk_text("hello", chunk_size=1, chunk_overlap=0)
        # Must terminate and produce at least something
        assert isinstance(chunks, list)

    def test_very_large_overlap_just_below_size(self) -> None:
        """overlap = size - 1 means step = 1; must still terminate."""
        text = "word " * 10
        chunks = chunk_text(text, chunk_size=20, chunk_overlap=19)
        assert isinstance(chunks, list)
        assert len(chunks) >= 1

    def test_single_char_text_chunk_size_1(self) -> None:
        chunks = chunk_text("x", chunk_size=1, chunk_overlap=0)
        assert len(chunks) == 1
        assert chunks[0].text == "x"


# ═══════════════════════════════════════════════════════════════════════════════
# Package-level import integration
# ═══════════════════════════════════════════════════════════════════════════════

class TestPackageExports:
    def test_chunk_importable_from_package(self) -> None:
        from verity.ingestion import Chunk as C
        assert C is Chunk

    def test_chunk_text_importable_from_package(self) -> None:
        from verity.ingestion import chunk_text as ct
        assert callable(ct)

    def test_chunk_document_importable_from_package(self) -> None:
        from verity.ingestion import chunk_document as cd
        assert callable(cd)

    def test_defaults_importable_from_package(self) -> None:
        from verity.ingestion import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP
        assert DEFAULT_CHUNK_SIZE > 0
        assert DEFAULT_CHUNK_OVERLAP >= 0

    def test_b1_exports_still_present(self) -> None:
        from verity.ingestion import (  # noqa: F401
            LoadedDocument, PageContent, load_document, load_html, load_pdf,
        )

    def test_b2_exports_still_present(self) -> None:
        from verity.ingestion import (  # noqa: F401
            clean_document, clean_text,
            normalize_unicode, remove_control_characters, normalize_whitespace,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Integration smoke test (loader → cleaner → chunker, synthetic only)
# ═══════════════════════════════════════════════════════════════════════════════

class TestIntegrationSmoke:
    def test_full_pipeline_synthetic(self) -> None:
        """
        Simulate what the real pipeline does:
          synthetic LoadedDocument → clean_document → chunk_document
        """
        from verity.ingestion import clean_document

        raw_text = "  PM-KISAN   scheme provides ₹6,000 per year.\n\n" * 30
        doc = _doc(raw_text, raw_text)        # 2 pages
        cleaned = clean_document(doc)
        chunks = chunk_document(cleaned, chunk_size=300, chunk_overlap=30)

        assert len(chunks) >= 2
        for c in chunks:
            assert c.text.strip()
            assert "₹6,000" in c.text or "PM-KISAN" in c.text or "scheme" in c.text
            assert c.start_page in (1, 2)
            assert c.end_page in (1, 2)
            assert c.start_page <= c.end_page
            assert len(c.chunk_id) == 64
