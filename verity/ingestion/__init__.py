"""
verity.ingestion – document loading, chunking, and Chroma ingestion.

Currently implemented
---------------------
  B1 loader   : load_document, load_pdf, load_html
  Structures  : PageContent, LoadedDocument
  B2 cleaner  : clean_document, clean_text, normalize_unicode,
                remove_control_characters, normalize_whitespace
  B3 chunker  : chunk_document, chunk_text
  Structures  : Chunk
"""
from verity.ingestion.loader import (
    LoadedDocument,
    PageContent,
    load_document,
    load_html,
    load_pdf,
)
from verity.ingestion.cleaner import (
    clean_document,
    clean_text,
    normalize_unicode,
    remove_control_characters,
    normalize_whitespace,
)
from verity.ingestion.chunker import (
    Chunk,
    chunk_document,
    chunk_text,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
)

__all__ = [
    # B1 – loader
    "LoadedDocument",
    "PageContent",
    "load_document",
    "load_html",
    "load_pdf",
    # B2 – cleaner
    "clean_document",
    "clean_text",
    "normalize_unicode",
    "remove_control_characters",
    "normalize_whitespace",
    # B3 – chunker
    "Chunk",
    "chunk_document",
    "chunk_text",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
]

