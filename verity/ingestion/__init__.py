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
  B4 metadata : load_sources_csv, find_source, enrich_chunks
  Structures  : SourceMetadata
  Exceptions  : MetadataError, MetadataLoadError, DuplicateSourceIdError,
                UnmatchedDocumentError, AmbiguousMatchError
  B5 embedder : embed_chunks, embed_query, embed_texts, get_embedding_model
  Structures  : EmbeddingResult, EmbeddingModel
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
from verity.ingestion.metadata import (
    SourceMetadata,
    MetadataError,
    MetadataLoadError,
    DuplicateSourceIdError,
    UnmatchedDocumentError,
    AmbiguousMatchError,
    load_sources_csv,
    find_source,
    enrich_chunks,
)
from verity.ingestion.embedder import (
    EmbeddingResult,
    EmbeddingModel,
    embed_chunks,
    embed_query,
    embed_texts,
    get_embedding_model,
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
    # B4 – metadata
    "SourceMetadata",
    "MetadataError",
    "MetadataLoadError",
    "DuplicateSourceIdError",
    "UnmatchedDocumentError",
    "AmbiguousMatchError",
    "load_sources_csv",
    "find_source",
    "enrich_chunks",
    # B5 – embedder
    "EmbeddingResult",
    "EmbeddingModel",
    "embed_chunks",
    "embed_query",
    "embed_texts",
    "get_embedding_model",
]

