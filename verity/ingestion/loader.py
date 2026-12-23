"""
verity/ingestion/loader.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
B1 – Document Loader.

Extracts text from government-scheme PDF and HTML documents while preserving
page structure.  This module is intentionally scope-limited to *loading only*;
chunking, embedding, and retrieval live in later stages.

Supported formats
-----------------
  .pdf   – PyMuPDF (``import pymupdf``), page-by-page extraction.
  .html  – BeautifulSoup 4, noisy elements removed, treated as a single page.
  .htm   – Same as .html.

Public API
----------
  load_document(file_path)  – Auto-detects format and returns a LoadedDocument.
  load_pdf(file_path)       – PDF-only loader.
  load_html(file_path)      – HTML-only loader.

Data structures
---------------
  PageContent    – (page_number, text) for one page of extracted content.
  LoadedDocument – Wraps a list of PageContent objects with metadata.
                   Exposes a ``full_text`` property for convenience.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf  # PyMuPDF ≥ 1.24; previously imported as fitz
try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None  # type: ignore

logger = logging.getLogger(__name__)

# ── HTML tags whose content adds no informational value ───────────────────────
_HTML_NOISE_TAGS: tuple[str, ...] = (
    "script",
    "style",
    "noscript",
    "nav",
    "footer",
    "header",
    "aside",
    "iframe",
)

# ── Supported extensions ───────────────────────────────────────────────────────
_PDF_EXTENSIONS = {".pdf"}
_HTML_EXTENSIONS = {".html", ".htm"}
_ALL_SUPPORTED = _PDF_EXTENSIONS | _HTML_EXTENSIONS


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PageContent:
    """
    Text extracted from a single page of a document.

    Attributes
    ----------
    page_number : 1-based page number.  HTML files always use page 1.
    text        : Extracted, whitespace-normalised text for this page.
    """

    page_number: int
    text: str


@dataclass
class LoadedDocument:
    """
    Result of loading one document file.

    Attributes
    ----------
    file_path : Absolute path to the source file.
    file_type : ``"pdf"`` or ``"html"``.
    pages     : Ordered list of :class:`PageContent` objects (non-empty pages only).

    Properties
    ----------
    full_text : All page texts joined by double newlines.
    """

    file_path: Path
    file_type: str
    pages: list[PageContent] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Return all page texts concatenated, separated by double newlines."""
        return "\n\n".join(p.text for p in self.pages)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _normalise_whitespace(text: str) -> str:
    """
    Collapse multiple blank lines to at most two, and strip leading/trailing
    whitespace.  This keeps paragraph structure intact while removing the
    excessive vertical spacing common in PDF-extracted text.
    """
    # Collapse runs of 3+ blank lines to two
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── PDF loader ────────────────────────────────────────────────────────────────

def load_pdf(file_path: str | Path) -> LoadedDocument:
    """
    Load a PDF file and extract text page by page using PyMuPDF.

    Parameters
    ----------
    file_path : Path to the PDF file.

    Returns
    -------
    LoadedDocument with one PageContent per non-empty page.

    Raises
    ------
    FileNotFoundError  : If ``file_path`` does not exist.
    ValueError         : If the file extension is not ``.pdf``.
    RuntimeError       : If PyMuPDF cannot open the file (e.g. corrupted PDF).
    """
    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    if path.suffix.lower() not in _PDF_EXTENSIONS:
        raise ValueError(
            f"Expected a .pdf file, got '{path.suffix}' for: {path.name}"
        )

    logger.info("Loading PDF: %s", path.name)

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise RuntimeError(f"PyMuPDF could not open '{path.name}': {exc}") from exc

    total_pages = doc.page_count
    pages: list[PageContent] = []
    with doc:
        for idx in range(total_pages):
            page = doc.load_page(idx)
            raw_text = page.get_text()
            text = _normalise_whitespace(raw_text)
            if not text:
                logger.debug("PDF '%s': skipping blank page %d", path.name, idx + 1)
                continue
            pages.append(PageContent(page_number=idx + 1, text=text))

    logger.info(
        "PDF '%s': %d non-empty page(s) extracted out of %d total.",
        path.name,
        len(pages),
        total_pages,
    )

    return LoadedDocument(file_path=path, file_type="pdf", pages=pages)


# ── HTML loader ───────────────────────────────────────────────────────────────

def load_html(file_path: str | Path) -> LoadedDocument:
    """
    Load an HTML file and extract readable text using BeautifulSoup.

    Noise elements (script, style, noscript, nav, footer, header, aside,
    iframe) are removed before text extraction.  The entire HTML document is
    treated as a single logical page (page_number = 1).

    Parameters
    ----------
    file_path : Path to the HTML / HTM file.

    Returns
    -------
    LoadedDocument with one PageContent (page 1) if text was found, or an
    empty pages list if the file contains no readable text after cleaning.

    Raises
    ------
    FileNotFoundError : If ``file_path`` does not exist.
    ValueError        : If the file extension is not ``.html`` or ``.htm``.
    """
    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"HTML file not found: {path}")

    if path.suffix.lower() not in _HTML_EXTENSIONS:
        raise ValueError(
            f"Expected an .html or .htm file, got '{path.suffix}' for: {path.name}"
        )

    logger.info("Loading HTML: %s", path.name)

    # UTF-8 with replacement so invalid bytes never crash the loader
    raw_html = path.read_text(encoding="utf-8", errors="replace")

    if BeautifulSoup is None:
        raise ImportError("beautifulsoup4 is required to load HTML files. Install with `pip install beautifulsoup4`.")

    soup = BeautifulSoup(raw_html, "html.parser")

    # Remove all noisy elements in-place
    for tag_name in _HTML_NOISE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    text = _normalise_whitespace(soup.get_text(separator="\n"))

    pages: list[PageContent] = []
    if text:
        pages.append(PageContent(page_number=1, text=text))
    else:
        logger.warning("HTML '%s': no readable text found after cleaning.", path.name)

    return LoadedDocument(file_path=path, file_type="html", pages=pages)


# ── Unified loader ────────────────────────────────────────────────────────────

def load_document(file_path: str | Path) -> LoadedDocument:
    """
    Auto-detect the file type and load the document.

    Supported extensions: ``.pdf``, ``.html``, ``.htm``.

    Parameters
    ----------
    file_path : Path to the document.

    Returns
    -------
    LoadedDocument populated by the appropriate loader.

    Raises
    ------
    FileNotFoundError : Propagated from the specific loader.
    ValueError        : If the file extension is not supported.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext in _PDF_EXTENSIONS:
        return load_pdf(path)

    if ext in _HTML_EXTENSIONS:
        return load_html(path)

    raise ValueError(
        f"Unsupported file extension '{ext}'. "
        f"Supported formats: {sorted(_ALL_SUPPORTED)}"
    )
