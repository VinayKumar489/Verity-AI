"""
verity.ingestion – document loading, chunking, and Chroma ingestion.

Currently implemented
---------------------
  B1 loader  : load_document, load_pdf, load_html
  Structures : PageContent, LoadedDocument
"""
from verity.ingestion.loader import (
    LoadedDocument,
    PageContent,
    load_document,
    load_html,
    load_pdf,
)

__all__ = [
    "LoadedDocument",
    "PageContent",
    "load_document",
    "load_html",
    "load_pdf",
]

