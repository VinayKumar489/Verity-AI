"""
verity/ingestion/chunker.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
B3 – Document Chunking.

Splits cleaned government-document text into overlapping character-window
chunks while preserving page provenance, source traceability, and word
boundaries.

Design principles
-----------------
- **Character-based windows**, not token-based.  No tokenizer dependency;
  stays CPU-friendly and deterministic across environments.
- **Word-boundary snapping**: the split point is walked back to the nearest
  whitespace so words are never cut in half.
- **Paragraph-aware**: the splitter prefers to end a chunk at a paragraph
  boundary (``\\n\\n``) when one falls within a configurable tolerance of the
  target size.  This keeps related sentences together.
- **Deterministic IDs**: chunk IDs are SHA-256 hashes of
  ``(source_file, chunk_index)`` – the same document always produces the
  same IDs, making re-ingestion idempotent.
- **Multi-page awareness**: ``chunk_document`` joins adjacent page texts with
  a ``\\f`` (form-feed) sentinel, tracks the byte position of each page
  boundary, and uses that mapping to record accurate ``start_page /
  end_page`` for every chunk.
- **No infinite loops**: every iteration of the sliding window advances by at
  least one character (enforced with an assertion).

Public API
----------
  Chunk             – Immutable dataclass for one text chunk.
  chunk_text(...)   – Chunk a plain string into a list of Chunk objects.
  chunk_document(…) – Chunk a LoadedDocument into a list of Chunk objects.

Defaults (overridable per call)
--------------------------------
  DEFAULT_CHUNK_SIZE    = 1_000  characters
  DEFAULT_CHUNK_OVERLAP = 150    characters
  PARAGRAPH_SNAP_BUFFER = 200    characters look-ahead for paragraph boundaries
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from verity.ingestion.loader import LoadedDocument

logger = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_CHUNK_SIZE: int = 1_000     # characters per chunk
DEFAULT_CHUNK_OVERLAP: int = 150    # character overlap between adjacent chunks
PARAGRAPH_SNAP_BUFFER: int = 200    # look-ahead window for paragraph snapping

# Sentinel used internally to mark page boundaries in the joined text
_PAGE_SEP: str = "\f"              # form-feed; not present in cleaned documents


# ── Chunk dataclass ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Chunk:
    """
    An immutable text chunk produced by the B3 chunker.

    Attributes
    ----------
    chunk_id    : Deterministic SHA-256 hex digest keyed by
                  ``source_file + chunk_index``.
    text        : The chunk's textual content.
    source_file : Absolute path (as a string) of the originating document.
    file_type   : ``"pdf"`` or ``"html"``.
    start_page  : 1-based page number where this chunk begins.
    end_page    : 1-based page number where this chunk ends (≥ start_page).
    chunk_index : 0-based position of this chunk in the document's chunk list.
    metadata    : Auxiliary key-value pairs (file type, page range, etc.)
                  for downstream retrieval and provenance use.
    """

    chunk_id: str
    text: str
    source_file: str
    file_type: str
    start_page: int
    end_page: int
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _make_chunk_id(source_file: str, chunk_index: int) -> str:
    """
    Return a deterministic SHA-256 identifier for a chunk.

    The ID is based solely on the source file path and the chunk's ordinal
    position, so re-ingesting the same document always yields the same IDs.
    """
    key = f"{source_file}::{chunk_index}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _snap_to_word_boundary(text: str, pos: int) -> int:
    """
    Walk *pos* backwards in *text* until a whitespace character is found.

    Returns the adjusted position.  If no whitespace is found before the
    start of the string, returns 0 (force-split).  This prevents cutting
    words in half.
    """
    if pos >= len(text):
        return len(text)
    # Walk back through non-whitespace
    while pos > 0 and not text[pos].isspace():
        pos -= 1
    return pos


def _snap_to_paragraph(text: str, start: int, end: int, buffer: int) -> int:
    """
    Look for a paragraph boundary (``\\n\\n``) in ``text[end : end+buffer]``.

    If found, return the position just after the paragraph break so the chunk
    ends naturally at a paragraph boundary.  Otherwise return *end* unchanged.

    Parameters
    ----------
    text   : Full text string being chunked.
    start  : Start of the current chunk window.
    end    : Proposed end of the current chunk window (after word-snap).
    buffer : How many characters beyond *end* to scan for a paragraph break.
    """
    scan_end = min(end + buffer, len(text))
    para_pos = text.find("\n\n", end, scan_end)
    if para_pos != -1:
        return para_pos + 2   # include the two newlines in this chunk
    return end


def _validate_params(chunk_size: int, chunk_overlap: int) -> None:
    """Raise ValueError for nonsensical chunking parameters."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be ≥ 1, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be ≥ 0, got {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than "
            f"chunk_size ({chunk_size})"
        )


# ── chunk_text ────────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    *,
    source_file: str = "",
    file_type: str = "",
    start_page: int = 1,
    end_page: int = 1,
) -> list[Chunk]:
    """
    Divide *text* into overlapping character-window chunks.

    Algorithm
    ---------
    1. Validate parameters.
    2. Slide a window of size *chunk_size* forward by ``chunk_size - chunk_overlap``
       characters on each step.
    3. Snap the window end backward to the nearest whitespace (word boundary).
    4. If a paragraph boundary (``\\n\\n``) falls within *PARAGRAPH_SNAP_BUFFER*
       characters beyond the word-snapped end, extend to include it (keeps
       paragraphs intact).
    5. Skip empty chunks.
    6. Advance start by ``chunk_size - chunk_overlap`` before the next iteration.
       If the computed advance is zero (pathological inputs), force advance by 1
       to guarantee termination.

    Parameters
    ----------
    text          : Cleaned text to chunk.
    chunk_size    : Target character count per chunk.
    chunk_overlap : Character count shared between adjacent chunks.
    source_file   : Path string recorded in every Chunk.
    file_type     : ``"pdf"`` or ``"html"`` recorded in every Chunk.
    start_page    : Page number recorded in every Chunk (use chunk_document for
                    accurate per-chunk page tracking).
    end_page      : Page number recorded in every Chunk.

    Returns
    -------
    List of :class:`Chunk` objects in document order.  Empty if *text* is
    empty or contains only whitespace.

    Raises
    ------
    ValueError : If *chunk_size* < 1, *chunk_overlap* < 0, or
                 *chunk_overlap* ≥ *chunk_size*.
    """
    _validate_params(chunk_size, chunk_overlap)

    text = text.strip()
    if not text:
        return []

    chunks: list[Chunk] = []
    start = 0
    step = chunk_size - chunk_overlap   # guaranteed > 0 by _validate_params

    while start < len(text):
        raw_end = start + chunk_size

        if raw_end >= len(text):
            # Last (possibly short) chunk – take everything remaining
            end = len(text)
        else:
            # Snap to word boundary
            end = _snap_to_word_boundary(text, raw_end)
            if end <= start:
                # Edge case: no whitespace found; force-cut at chunk_size
                end = raw_end

            # Optionally extend to nearest paragraph boundary
            end = _snap_to_paragraph(text, start, end, PARAGRAPH_SNAP_BUFFER)

        chunk_text_slice = text[start:end].strip()

        if chunk_text_slice:
            idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(source_file, idx),
                    text=chunk_text_slice,
                    source_file=source_file,
                    file_type=file_type,
                    start_page=start_page,
                    end_page=end_page,
                    chunk_index=idx,
                    metadata={
                        "source_file": source_file,
                        "file_type": file_type,
                        "chunk_index": idx,
                        "start_page": start_page,
                        "end_page": end_page,
                    },
                )
            )

        # Advance start; guarantee progress
        new_start = start + step
        if new_start <= start:
            new_start = start + 1   # absolute safety net – cannot loop forever
        start = new_start

    return chunks


# ── chunk_document ────────────────────────────────────────────────────────────

def chunk_document(
    document: LoadedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Chunk every page of a :class:`~verity.ingestion.loader.LoadedDocument`
    into overlapping :class:`Chunk` objects while preserving page provenance.

    Strategy
    --------
    Pages are joined into one continuous string with a ``\\f`` (form-feed)
    sentinel between them.  The character offset of each page boundary is
    recorded so that every chunk knows which pages it spans.

    This approach lets a chunk that starts near the bottom of page 3 and ends
    at the top of page 4 correctly report ``start_page=3, end_page=4``.

    Parameters
    ----------
    document      : A :class:`~verity.ingestion.loader.LoadedDocument` (B1 output,
                    optionally cleaned by B2).
    chunk_size    : Target character count per chunk.
    chunk_overlap : Character count shared between adjacent chunks.

    Returns
    -------
    List of :class:`Chunk` objects in document order.  Returns an empty list
    if the document has no pages or all pages are empty.

    Raises
    ------
    ValueError : Propagated from :func:`chunk_text` for invalid parameters.
    """
    _validate_params(chunk_size, chunk_overlap)

    if not document.pages:
        logger.debug("chunk_document: document has no pages – returning empty list.")
        return []

    source_file = str(document.file_path)

    # ── Build a single joined string with form-feed sentinels ─────────────────
    # page_boundaries[i] = (start_char_offset, end_char_offset, page_number)
    # for the i-th page in the joined string.
    page_boundaries: list[tuple[int, int, int]] = []
    parts: list[str] = []
    cursor = 0

    for page in document.pages:
        page_start = cursor
        parts.append(page.text)
        cursor += len(page.text)
        page_boundaries.append((page_start, cursor, page.page_number))
        # Add separator (not part of any page's text range)
        parts.append(_PAGE_SEP)
        cursor += len(_PAGE_SEP)

    joined = "".join(parts)

    # ── Slide the window; remove form-feeds from each slice ───────────────────
    step = chunk_size - chunk_overlap
    all_chunks: list[Chunk] = []
    start = 0

    while start < len(joined):
        raw_end = start + chunk_size

        if raw_end >= len(joined):
            end = len(joined)
        else:
            end = _snap_to_word_boundary(joined, raw_end)
            if end <= start:
                end = raw_end
            end = _snap_to_paragraph(joined, start, end, PARAGRAPH_SNAP_BUFFER)

        slice_text = joined[start:end].replace(_PAGE_SEP, " ").strip()

        if slice_text:
            # Determine which pages this chunk overlaps
            start_page = _page_at(page_boundaries, start)
            end_page = _page_at(page_boundaries, max(start, end - 1))

            idx = len(all_chunks)
            all_chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(source_file, idx),
                    text=slice_text,
                    source_file=source_file,
                    file_type=document.file_type,
                    start_page=start_page,
                    end_page=end_page,
                    chunk_index=idx,
                    metadata={
                        "source_file": source_file,
                        "file_type": document.file_type,
                        "chunk_index": idx,
                        "start_page": start_page,
                        "end_page": end_page,
                    },
                )
            )

        new_start = start + step
        if new_start <= start:
            new_start = start + 1
        start = new_start

    logger.info(
        "chunk_document: '%s' → %d chunk(s) from %d page(s).",
        document.file_path.name,
        len(all_chunks),
        len(document.pages),
    )
    return all_chunks


def _page_at(
    page_boundaries: list[tuple[int, int, int]],
    char_offset: int,
) -> int:
    """
    Return the 1-based page number that contains *char_offset* in the joined
    string.  Falls back to the last page's number if *char_offset* is beyond
    all recorded boundaries (e.g. it lands in a ``\\f`` separator).
    """
    for page_start, page_end, page_num in page_boundaries:
        if page_start <= char_offset < page_end:
            return page_num
    # offset is in a separator or past the last page → attribute to last page
    return page_boundaries[-1][2]
