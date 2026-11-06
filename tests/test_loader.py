"""
tests/test_loader.py
~~~~~~~~~~~~~~~~~~~~
Pytest suite for B1 – Document Loader (verity/ingestion/loader.py).

Strategy
--------
All tests use temporary files built in memory so they never depend on real
government-scheme documents.  Fixtures create the smallest valid PDF / HTML
content needed to exercise each behaviour.

Test classes
------------
TestPageContent        – dataclass construction and immutability.
TestLoadedDocument     – dataclass + full_text property.
TestPDFLoader          – load_pdf: success, blank pages, bad path, bad ext.
TestHTMLLoader         – load_html: success, noise removal, bad path, bad ext.
TestUnifiedLoader      – load_document: auto-dispatch, unsupported extension.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pymupdf
import pytest

from verity.ingestion.loader import (
    LoadedDocument,
    PageContent,
    load_document,
    load_html,
    load_pdf,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers / Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

def _make_pdf(path: Path, pages: list[str]) -> Path:
    """
    Create a minimal, valid PDF at *path* with one text block per entry in
    *pages*.  An empty string produces a blank (whitespace-only) page.
    """
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text.strip():
            page.insert_text((72, 72), text, fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


def _make_html(path: Path, body: str) -> Path:
    """Write a minimal HTML document containing *body* to *path*."""
    html = textwrap.dedent(f"""\
        <!DOCTYPE html>
        <html>
        <head><title>Test</title></head>
        <body>
        {body}
        </body>
        </html>
    """)
    path.write_text(html, encoding="utf-8")
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# PageContent
# ═══════════════════════════════════════════════════════════════════════════════

class TestPageContent:
    def test_stores_fields(self) -> None:
        pc = PageContent(page_number=3, text="Some scheme text.")
        assert pc.page_number == 3
        assert pc.text == "Some scheme text."

    def test_is_immutable(self) -> None:
        """PageContent is a frozen dataclass – attribute assignment must fail."""
        pc = PageContent(page_number=1, text="hello")
        with pytest.raises((AttributeError, TypeError)):
            pc.text = "mutated"  # type: ignore[misc]


# ═══════════════════════════════════════════════════════════════════════════════
# LoadedDocument
# ═══════════════════════════════════════════════════════════════════════════════

class TestLoadedDocument:
    def test_full_text_joins_pages(self) -> None:
        pages = [
            PageContent(page_number=1, text="Page one content."),
            PageContent(page_number=2, text="Page two content."),
        ]
        doc = LoadedDocument(file_path=Path("x.pdf"), file_type="pdf", pages=pages)
        assert doc.full_text == "Page one content.\n\nPage two content."

    def test_full_text_empty_when_no_pages(self) -> None:
        doc = LoadedDocument(file_path=Path("x.pdf"), file_type="pdf", pages=[])
        assert doc.full_text == ""

    def test_file_type_stored(self) -> None:
        doc = LoadedDocument(file_path=Path("x.html"), file_type="html")
        assert doc.file_type == "html"

    def test_pages_default_empty(self) -> None:
        doc = LoadedDocument(file_path=Path("x.pdf"), file_type="pdf")
        assert doc.pages == []


# ═══════════════════════════════════════════════════════════════════════════════
# PDF Loader
# ═══════════════════════════════════════════════════════════════════════════════

class TestPDFLoader:
    def test_loads_single_page(self, tmp_path: Path) -> None:
        pdf = _make_pdf(tmp_path / "single.pdf", ["PM-KISAN provides Rs 6000 per year."])
        result = load_pdf(pdf)
        assert result.file_type == "pdf"
        assert len(result.pages) == 1
        assert result.pages[0].page_number == 1
        assert "PM-KISAN" in result.pages[0].text

    def test_loads_multiple_pages(self, tmp_path: Path) -> None:
        pdf = _make_pdf(
            tmp_path / "multi.pdf",
            ["First page content.", "Second page content.", "Third page content."],
        )
        result = load_pdf(pdf)
        assert len(result.pages) == 3
        # Page numbers must be 1-based and sequential
        assert [p.page_number for p in result.pages] == [1, 2, 3]

    def test_skips_blank_pages(self, tmp_path: Path) -> None:
        """Blank pages (no extractable text) should be silently skipped."""
        pdf = _make_pdf(
            tmp_path / "blanks.pdf",
            ["Real content here.", ""],  # second page is blank
        )
        result = load_pdf(pdf)
        assert len(result.pages) == 1
        assert result.pages[0].page_number == 1

    def test_full_text_property(self, tmp_path: Path) -> None:
        pdf = _make_pdf(tmp_path / "ft.pdf", ["Alpha.", "Beta."])
        result = load_pdf(pdf)
        assert "Alpha." in result.full_text
        assert "Beta." in result.full_text

    def test_file_path_is_absolute(self, tmp_path: Path) -> None:
        pdf = _make_pdf(tmp_path / "abs.pdf", ["content"])
        result = load_pdf(pdf)
        assert result.file_path.is_absolute()

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            load_pdf(tmp_path / "ghost.pdf")

    def test_wrong_extension_raises_value_error(self, tmp_path: Path) -> None:
        txt_file = tmp_path / "doc.txt"
        txt_file.write_text("some text")
        with pytest.raises(ValueError, match=r"\.txt"):
            load_pdf(txt_file)

    def test_accepts_string_path(self, tmp_path: Path) -> None:
        pdf = _make_pdf(tmp_path / "strpath.pdf", ["content"])
        result = load_pdf(str(pdf))  # str, not Path
        assert len(result.pages) >= 1

    def test_all_blank_pdf_returns_empty_pages(self, tmp_path: Path) -> None:
        """A PDF where every page is blank yields an empty pages list."""
        pdf = _make_pdf(tmp_path / "allblank.pdf", ["", ""])
        result = load_pdf(pdf)
        assert result.pages == []


# ═══════════════════════════════════════════════════════════════════════════════
# HTML Loader
# ═══════════════════════════════════════════════════════════════════════════════

class TestHTMLLoader:
    def test_loads_basic_html(self, tmp_path: Path) -> None:
        html = _make_html(
            tmp_path / "basic.html",
            "<p>Pradhan Mantri Ujjwala Yojana provides free LPG connections.</p>",
        )
        result = load_html(html)
        assert result.file_type == "html"
        assert len(result.pages) == 1
        assert result.pages[0].page_number == 1
        assert "Ujjwala" in result.pages[0].text

    def test_removes_script_tags(self, tmp_path: Path) -> None:
        html = _make_html(
            tmp_path / "script.html",
            """
            <p>Visible content.</p>
            <script>alert('do not include this');</script>
            """,
        )
        result = load_html(html)
        assert "alert" not in result.full_text
        assert "Visible content" in result.full_text

    def test_removes_style_tags(self, tmp_path: Path) -> None:
        html = _make_html(
            tmp_path / "style.html",
            """
            <style>body { color: red; }</style>
            <p>Scheme details here.</p>
            """,
        )
        result = load_html(html)
        assert "color" not in result.full_text
        assert "Scheme details" in result.full_text

    def test_removes_nav_tags(self, tmp_path: Path) -> None:
        html = _make_html(
            tmp_path / "nav.html",
            """
            <nav>Home | About | Contact</nav>
            <p>Eligibility criteria for PMAY.</p>
            """,
        )
        result = load_html(html)
        assert "Home | About" not in result.full_text
        assert "Eligibility criteria" in result.full_text

    def test_removes_footer_tags(self, tmp_path: Path) -> None:
        html = _make_html(
            tmp_path / "footer.html",
            """
            <p>Main scheme content.</p>
            <footer>Copyright 2024 Government of India</footer>
            """,
        )
        result = load_html(html)
        assert "Copyright" not in result.full_text
        assert "Main scheme content" in result.full_text

    def test_removes_noscript_tags(self, tmp_path: Path) -> None:
        html = _make_html(
            tmp_path / "noscript.html",
            """
            <p>Content here.</p>
            <noscript>Please enable JavaScript.</noscript>
            """,
        )
        result = load_html(html)
        assert "enable JavaScript" not in result.full_text

    def test_htm_extension_accepted(self, tmp_path: Path) -> None:
        htm = tmp_path / "page.htm"
        _make_html(htm, "<p>HTM file content.</p>")
        result = load_html(htm)
        assert len(result.pages) == 1
        assert "HTM file content" in result.full_text

    def test_html_always_page_number_1(self, tmp_path: Path) -> None:
        html = _make_html(tmp_path / "pn.html", "<p>Some content.</p>")
        result = load_html(html)
        assert result.pages[0].page_number == 1

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            load_html(tmp_path / "missing.html")

    def test_wrong_extension_raises_value_error(self, tmp_path: Path) -> None:
        pdf_file = tmp_path / "doc.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 fake")
        with pytest.raises(ValueError, match=r"\.pdf"):
            load_html(pdf_file)

    def test_accepts_string_path(self, tmp_path: Path) -> None:
        html = _make_html(tmp_path / "strpath.html", "<p>content</p>")
        result = load_html(str(html))
        assert len(result.pages) == 1

    def test_handles_utf8_with_non_ascii(self, tmp_path: Path) -> None:
        """Devanagari and other non-ASCII characters should not crash the loader."""
        html = tmp_path / "unicode.html"
        html.write_text(
            "<!DOCTYPE html><html><body><p>प्रधानमंत्री किसान सम्मान निधि</p></body></html>",
            encoding="utf-8",
        )
        result = load_html(html)
        assert len(result.pages) == 1
        # At minimum the devanagari text should appear
        assert "किसान" in result.full_text


# ═══════════════════════════════════════════════════════════════════════════════
# Unified Loader
# ═══════════════════════════════════════════════════════════════════════════════

class TestUnifiedLoader:
    def test_dispatches_to_pdf_loader(self, tmp_path: Path) -> None:
        pdf = _make_pdf(tmp_path / "dispatch.pdf", ["Scheme text."])
        result = load_document(pdf)
        assert result.file_type == "pdf"

    def test_dispatches_to_html_loader(self, tmp_path: Path) -> None:
        html = _make_html(tmp_path / "dispatch.html", "<p>Scheme text.</p>")
        result = load_document(html)
        assert result.file_type == "html"

    def test_dispatches_htm_to_html_loader(self, tmp_path: Path) -> None:
        htm = tmp_path / "dispatch.htm"
        _make_html(htm, "<p>HTM content.</p>")
        result = load_document(htm)
        assert result.file_type == "html"

    def test_unsupported_extension_raises_value_error(self, tmp_path: Path) -> None:
        docx = tmp_path / "report.docx"
        docx.write_bytes(b"fake docx content")
        with pytest.raises(ValueError, match="Unsupported file extension"):
            load_document(docx)

    def test_txt_extension_raises_value_error(self, tmp_path: Path) -> None:
        txt = tmp_path / "notes.txt"
        txt.write_text("plain text")
        with pytest.raises(ValueError, match="Unsupported file extension"):
            load_document(txt)

    def test_missing_pdf_propagates_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_document(tmp_path / "ghost.pdf")

    def test_missing_html_propagates_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_document(tmp_path / "ghost.html")

    def test_accepts_string_path(self, tmp_path: Path) -> None:
        pdf = _make_pdf(tmp_path / "str.pdf", ["content"])
        result = load_document(str(pdf))
        assert result.file_type == "pdf"
