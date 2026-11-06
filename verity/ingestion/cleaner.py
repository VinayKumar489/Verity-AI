"""
verity/ingestion/cleaner.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
B2 – Text Cleaning and Normalization.

Cleans text that has been extracted from government-scheme PDF and HTML
documents.  The cleaner corrects *formatting artifacts only*; it never
rewrites, summarises, or removes factual content.

Factual-preservation guarantee
--------------------------------
The following must survive cleaning unchanged:
  - Currency amounts   (₹6,000  /  Rs. 300 per refill)
  - Dates              (31 March 2026)
  - Numerical values   (70 years and above)
  - Negations          (not, never, unless, no)
  - Policy punctuation (colons, semicolons, parentheses, dashes)
  - Devanagari and other Unicode scripts used in Indian government text

Cleaning pipeline (applied in this order by clean_text)
---------------------------------------------------------
  1. normalize_unicode        – NFC normalisation; composes precomposed forms.
  2. remove_control_characters – Strips C0/C1 control bytes; keeps \\n and \\t.
  3. normalize_whitespace      – Collapses runs of spaces/non-breaking spaces;
                                 limits consecutive blank lines to two.

Public API
----------
  normalize_unicode(text)       -> str
  remove_control_characters(text) -> str
  normalize_whitespace(text)    -> str
  clean_text(text)              -> str
  clean_document(document)      -> LoadedDocument
"""
from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

from verity.ingestion.loader import LoadedDocument, PageContent

logger = logging.getLogger(__name__)

# ── Character-category sets ───────────────────────────────────────────────────
# Unicode general categories we unconditionally remove:
#   Cc = Other, Control  (but we exempt U+0009 TAB and U+000A LINE FEED)
#   Cf = Other, Format   (soft-hyphen U+00AD, zero-width spaces, etc.)
#
# We do NOT remove:
#   Co = Private Use      – some fonts map symbols here; safer to keep
#   Cs = Surrogate        – handled implicitly by Python's str
#   Zs = Space separator  – handled in normalize_whitespace, not here
#
_KEEP_CONTROL = {"\t", "\n"}  # the two control chars we always preserve


def _is_removable_control(char: str) -> bool:
    """Return True if *char* is a control or format character we should drop."""
    if char in _KEEP_CONTROL:
        return False
    cat = unicodedata.category(char)
    # Cc = control, Cf = format (zero-width joiners, BOM, etc.)
    return cat in ("Cc", "Cf")


# Pre-compiled regex patterns
_RE_MULTI_BLANK_LINES = re.compile(r"\n{3,}")          # 3+ consecutive newlines
_RE_MULTI_SPACE = re.compile(r"[^\S\n]+")              # horizontal whitespace run
_NON_BREAKING_SPACE = "\u00a0"                         # U+00A0 NO-BREAK SPACE
_NARROW_NO_BREAK_SPACE = "\u202f"                      # U+202F NARROW NO-BREAK SPACE
_ZERO_WIDTH_SPACE = "\u200b"                           # U+200B ZERO WIDTH SPACE


# ── A. Unicode normalization ──────────────────────────────────────────────────

def normalize_unicode(text: str) -> str:
    """
    Apply Unicode NFC normalization to *text*.

    NFC (Canonical Decomposition followed by Canonical Composition) ensures
    that precomposed characters (e.g. ``é`` as a single code point) are used
    consistently, which prevents spurious mismatches during downstream
    keyword search and NLI.

    Parameters
    ----------
    text : Raw extracted text string.

    Returns
    -------
    NFC-normalised string.  All characters – including ₹, Devanagari,
    mathematical symbols – are preserved.
    """
    return unicodedata.normalize("NFC", text)


# ── B. Control-character removal ──────────────────────────────────────────────

def remove_control_characters(text: str) -> str:
    """
    Strip control and format characters from *text*, keeping ``\\n`` and ``\\t``.

    Characters removed
    ------------------
    - Unicode general category **Cc** (C0 and C1 controls) except U+0009 TAB
      and U+000A LINE FEED.
    - Unicode general category **Cf** (format characters): soft-hyphen
      (U+00AD), zero-width space (U+200B), zero-width non-joiner (U+200C),
      zero-width joiner (U+200D), word-joiner (U+2060), byte-order mark
      (U+FEFF / U+FFFE), etc.

    Characters preserved
    --------------------
    - Newline ``\\n`` (U+000A) – paragraph structure.
    - Tab ``\\t`` (U+0009) – table / list indentation.
    - All printable Unicode: Latin, Devanagari, Bengali, digits, punctuation,
      currency (₹, $, £, €), mathematical symbols.

    Parameters
    ----------
    text : Text after :func:`normalize_unicode`.

    Returns
    -------
    String with control/format characters removed.
    """
    return "".join(ch for ch in text if not _is_removable_control(ch))


# ── C. Whitespace normalization ───────────────────────────────────────────────

def normalize_whitespace(text: str) -> str:
    """
    Normalise whitespace in *text* without altering factual content.

    Operations performed (in order)
    --------------------------------
    1. Replace non-breaking spaces (U+00A0, U+202F) with ordinary spaces.
    2. Collapse any run of horizontal whitespace (spaces, tabs-as-indent
       *within* a line) to a single ASCII space – but keep intentional ``\\t``
       separators between words to avoid merging table columns.
       Actually: replace runs of one or more horizontal whitespace **characters
       that are not newlines** with a single space.  This covers U+00A0 that
       slipped through, multiple adjacent spaces, and Windows ``\\r\\n`` remnants.
    3. Strip leading / trailing whitespace from the whole string.
    4. Collapse three or more consecutive blank lines (``\\n\\n\\n+``) to two
       newlines, preserving paragraph separation.

    Factual content preserved
    -------------------------
    - Sentence text, punctuation, digits, currency symbols are untouched.
    - A single blank line between paragraphs is left as-is.

    Parameters
    ----------
    text : Text after :func:`remove_control_characters`.

    Returns
    -------
    Whitespace-normalised string.
    """
    # Step 1 – replace non-breaking / narrow-no-break spaces with plain space
    text = text.replace(_NON_BREAKING_SPACE, " ")
    text = text.replace(_NARROW_NO_BREAK_SPACE, " ")

    # Step 2 – collapse horizontal-whitespace runs (excludes \n) to one space
    text = _RE_MULTI_SPACE.sub(" ", text)

    # Step 3 – strip leading / trailing whitespace
    text = text.strip()

    # Step 4 – collapse 3+ consecutive newlines to exactly two
    text = _RE_MULTI_BLANK_LINES.sub("\n\n", text)

    return text


# ── D. Combined pipeline ──────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Run the full three-step cleaning pipeline on a raw text string.

    Pipeline order
    --------------
    1. :func:`normalize_unicode`           – NFC composition.
    2. :func:`remove_control_characters`   – strip Cc / Cf chars.
    3. :func:`normalize_whitespace`        – space / blank-line normalisation.

    Parameters
    ----------
    text : Raw extracted text (from PDF or HTML loader).

    Returns
    -------
    Cleaned text string.  Factual content is guaranteed to be preserved.
    """
    text = normalize_unicode(text)
    text = remove_control_characters(text)
    text = normalize_whitespace(text)
    return text


# ── E. Document-level cleaner ─────────────────────────────────────────────────

def clean_document(document: LoadedDocument) -> LoadedDocument:
    """
    Clean the text of every page in *document* and return a **new**
    :class:`~verity.ingestion.loader.LoadedDocument`.

    The original *document* is never mutated (PageContent is frozen; a new
    LoadedDocument is constructed and returned).

    Parameters
    ----------
    document : A :class:`~verity.ingestion.loader.LoadedDocument` produced by
               the B1 loader.

    Returns
    -------
    New LoadedDocument with:
      - Same ``file_path`` and ``file_type``.
      - Same page numbers.
      - Cleaned text for each page.
      - Pages where the text becomes empty after cleaning are silently dropped.
    """
    cleaned_pages: list[PageContent] = []

    for page in document.pages:
        cleaned = clean_text(page.text)
        if cleaned:
            cleaned_pages.append(PageContent(page_number=page.page_number, text=cleaned))
        else:
            logger.debug(
                "clean_document: page %d became empty after cleaning – dropping.",
                page.page_number,
            )

    return LoadedDocument(
        file_path=document.file_path,
        file_type=document.file_type,
        pages=cleaned_pages,
    )
