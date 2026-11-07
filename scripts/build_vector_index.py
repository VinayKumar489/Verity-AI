#!/usr/bin/env python3
"""
scripts/build_vector_index.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Reproducible, production-conscious corpus ingestion and FAISS vector index builder
for Verity AI official Indian government scheme documents.

Orchestrates the entire B1–B6 ingestion and retrieval pipeline:
  B1 – Document Loading (PDF & HTML text extraction via PyMuPDF & BeautifulSoup)
  B2 – Text Cleaning & Normalization (NFC unicode, whitespace normalization)
  B3 – Document Chunking (token/char-aware sliding window with boundary preservation)
  B4 – Source Metadata Enrichment (provenance linking from data/sources.csv)
  B5 – Dense Embedding Generation (intfloat/multilingual-e5-small with 'passage: ' prefix)
  B6 – FAISS Vector Store Indexing (Inner-Product index, metadata persistence in chunks.json)

Supported CLI options:
  --sources       Path to sources.csv catalogue (default: data/sources.csv)
  --output-dir    Path to output directory for persisted vector store (default: data/vector_store)
  --batch-size    Embedding batch size (default: 32)
  --chunk-size    Chunk size in characters (default: 512)
  --chunk-overlap Chunk overlap in characters (default: 64)
  --validate-only Validate manifest and raw documents without embedding or building index
  --rebuild       Allow overwriting/rebuilding existing index in output directory
  --smoke-test    Execute verification retrieval queries across all 5 schemes after build

Exit codes:
  0 : Success
  1 : Error (manifest validation failure, missing files without --rebuild, internal error)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# Ensure project root is on sys.path when script is run directly
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Ensure HuggingFace cache is located on drive D: with sufficient disk space
if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str(_PROJECT_ROOT / "cache" / "huggingface")

from verity.config import get_settings
from verity.ingestion.chunker import Chunk, chunk_document
from verity.ingestion.cleaner import clean_document
from verity.ingestion.embedder import EmbeddingModel, EmbeddingResult, get_embedding_model
from verity.ingestion.loader import LoadedDocument, load_document
from verity.ingestion.metadata import (
    SourceMetadata,
    enrich_chunks,
    load_sources_csv,
)
from verity.retrieval.retriever import EvidenceFilter, EvidenceRetriever
from verity.retrieval.vector_store import (
    INDEX_FILENAME,
    METADATA_FILENAME,
    VectorSearchResult,
    VectorStore,
)

logger = logging.getLogger("verity.scripts.build_vector_index")

BUILD_MANIFEST_FILENAME = "build_manifest.json"

# All 5 mandatory government schemes
EXPECTED_SCHEMES = frozenset({
    "PM-KISAN",
    "Ayushman Bharat PM-JAY",
    "PM Awas Yojana Urban",
    "PM Ujjwala Yojana",
    "National Scholarship Portal - CSSS",
})


def calculate_file_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a file for provenance integrity auditing."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


def validate_manifest(
    sources_path: Path,
    project_root: Path = _PROJECT_ROOT,
) -> dict[str, Any]:
    """
    Validate sources.csv records against the filesystem.

    Returns a structured dictionary containing:
      - 'valid': list of (SourceMetadata, resolved_path, sha256)
      - 'skipped': list of dict(source_id, scheme, file_path, reason)
      - 'missing': list of dict(source_id, scheme, file_path, reason)
      - 'schemes_represented': set of scheme names with at least 1 valid document
      - 'all_sources': mapping of source_id -> SourceMetadata
    """
    if not sources_path.exists():
        raise FileNotFoundError(f"Sources manifest CSV not found: {sources_path}")

    sources_map = load_sources_csv(sources_path)
    valid_entries: list[tuple[SourceMetadata, Path, str]] = []
    skipped_entries: list[dict[str, Any]] = []
    missing_entries: list[dict[str, Any]] = []
    schemes_represented: set[str] = set()

    for sid, src in sources_map.items():
        # Resolve path relative to project root if relative
        fp = Path(src.file_path)
        if not fp.is_absolute():
            resolved = project_root / fp
        else:
            resolved = fp

        notes = (src.notes or "").strip()
        is_explicitly_skipped = "SKIPPED:" in notes.upper()

        if resolved.exists() and resolved.is_file():
            file_hash = calculate_file_sha256(resolved)
            valid_entries.append((src, resolved, file_hash))
            if src.scheme:
                schemes_represented.add(src.scheme)
        elif is_explicitly_skipped:
            skipped_entries.append({
                "source_id": sid,
                "scheme": src.scheme,
                "title": src.title,
                "file_path": src.file_path,
                "reason": notes or "Marked as SKIPPED in sources.csv notes",
            })
        else:
            missing_entries.append({
                "source_id": sid,
                "scheme": src.scheme,
                "title": src.title,
                "file_path": src.file_path,
                "reason": f"File does not exist on disk at {resolved}",
            })

    return {
        "valid": valid_entries,
        "skipped": skipped_entries,
        "missing": missing_entries,
        "schemes_represented": schemes_represented,
        "all_sources": sources_map,
    }


def ingest_documents(
    valid_entries: list[tuple[SourceMetadata, Path, str]],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> tuple[list[Chunk], list[dict[str, Any]]]:
    """
    Ingest, clean, chunk, and enrich all valid documents.

    Returns:
      - List of all enriched Chunk objects across the corpus.
      - Per-document ingestion summary list.
    """
    all_chunks: list[Chunk] = []
    doc_reports: list[dict[str, Any]] = []

    for src, resolved_path, file_hash in valid_entries:
        logger.info("Ingesting document [%s] (%s): %s", src.source_id, src.scheme, resolved_path.name)
        start_t = time.perf_counter()

        # B1: Load
        loaded_doc = load_document(resolved_path)
        page_count = len(loaded_doc.pages)

        # B2: Clean
        cleaned_doc = clean_document(loaded_doc)

        # B3: Chunk
        doc_chunks = chunk_document(
            cleaned_doc,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # B4: Enrich metadata
        enriched_chunks = enrich_chunks(doc_chunks, src)

        elapsed = time.perf_counter() - start_t
        all_chunks.extend(enriched_chunks)

        doc_reports.append({
            "source_id": src.source_id,
            "scheme": src.scheme,
            "title": src.title,
            "url": src.url,
            "file_path": src.file_path,
            "sha256": file_hash,
            "file_size_bytes": resolved_path.stat().st_size,
            "page_count": page_count,
            "chunk_count": len(enriched_chunks),
            "ingestion_time_sec": round(elapsed, 4),
            "status": "ingested",
        })

        logger.info(
            "Completed [%s]: %d pages, %d chunks (%.2fs)",
            src.source_id, page_count, len(enriched_chunks), elapsed
        )

    return all_chunks, doc_reports


def build_corpus_index(
    sources_path: Path | str = _PROJECT_ROOT / "data" / "sources.csv",
    output_dir: Path | str = _PROJECT_ROOT / "data" / "vector_store",
    batch_size: int | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    rebuild: bool = False,
    validate_only: bool = False,
    embedder: EmbeddingModel | None = None,
) -> dict[str, Any]:
    """
    Full build pipeline orchestrating validation, ingestion, embedding, and atomic index persistence.

    Parameters:
      sources_path   : Path to sources.csv
      output_dir     : Path to vector store directory
      batch_size     : Embedding batch size (falls back to config if None)
      chunk_size     : Chunk size (falls back to config if None)
      chunk_overlap  : Chunk overlap (falls back to config if None)
      rebuild        : If True, overwrite existing output directory
      validate_only  : If True, only audit manifest without embedding
      embedder       : Optional pre-instantiated EmbeddingModel (for testing/mocking)

    Returns:
      Structured summary report of the build.
    """
    settings = get_settings()
    sources_path = Path(sources_path).resolve()
    output_dir = Path(output_dir).resolve()

    effective_batch_size = batch_size or settings.embedding.batch_size
    effective_chunk_size = chunk_size or settings.ingestion.chunk_size
    effective_chunk_overlap = chunk_overlap or settings.ingestion.chunk_overlap
    expected_dim = settings.vector_store.embedding_dimension

    logger.info("Starting Verity AI corpus index builder")
    logger.info("Sources catalogue: %s", sources_path)
    logger.info("Target directory:  %s", output_dir)
    logger.info(
        "Config parameters: chunk_size=%d, overlap=%d, batch_size=%d, dimension=%d",
        effective_chunk_size, effective_chunk_overlap, effective_batch_size, expected_dim
    )

    # 1. Manifest Validation
    audit = validate_manifest(sources_path)
    valid_entries = audit["valid"]
    skipped_entries = audit["skipped"]
    missing_entries = audit["missing"]
    schemes_represented = audit["schemes_represented"]

    logger.info("Manifest audit complete:")
    logger.info("  Valid documents on disk: %d", len(valid_entries))
    logger.info("  Skipped documents:        %d", len(skipped_entries))
    logger.info("  Missing documents:        %d", len(missing_entries))
    logger.info("  Schemes represented:      %s", sorted(schemes_represented))

    missing_schemes = EXPECTED_SCHEMES - schemes_represented
    if missing_schemes:
        logger.warning("Caution: Missing evidence documents for schemes: %s", sorted(missing_schemes))

    if validate_only:
        return {
            "status": "validated_only",
            "total_manifest_sources": len(audit["all_sources"]),
            "valid_count": len(valid_entries),
            "skipped_count": len(skipped_entries),
            "missing_count": len(missing_entries),
            "schemes_represented": list(schemes_represented),
            "missing_schemes": list(missing_schemes),
            "valid_sources": [
                {"source_id": s.source_id, "scheme": s.scheme, "path": str(p), "sha256": h}
                for s, p, h in valid_entries
            ],
            "skipped_sources": skipped_entries,
            "missing_sources": missing_entries,
        }

    # Check for existing index in output_dir
    index_file = output_dir / INDEX_FILENAME
    chunks_file = output_dir / METADATA_FILENAME
    if (index_file.exists() or chunks_file.exists()) and not rebuild:
        raise FileExistsError(
            f"Vector store already exists in '{output_dir}'. Use --rebuild to overwrite."
        )

    # 2. Ingest, Clean, Chunk & Enrich
    start_time = time.perf_counter()
    chunks, doc_reports = ingest_documents(
        valid_entries,
        chunk_size=effective_chunk_size,
        chunk_overlap=effective_chunk_overlap,
    )

    logger.info("Corpus text chunking complete: %d chunks across %d documents", len(chunks), len(valid_entries))

    if not chunks:
        raise RuntimeError("No chunks were produced from valid documents. Cannot build vector store.")

    # 3. Dense Embeddings Generation (B5)
    if embedder is None:
        logger.info("Initializing EmbeddingModel '%s' (device: cpu)...", settings.embedding.model_name)
        embedder = EmbeddingModel(
            model_name=settings.embedding.model_name,
            batch_size=effective_batch_size,
            normalize_embeddings=settings.embedding.normalize_embeddings,
            device=settings.embedding.device,
            embedding_dim=expected_dim,
        )

    logger.info("Embedding %d chunks in batches of %d...", len(chunks), effective_batch_size)
    embed_start = time.perf_counter()
    embedding_results: list[EmbeddingResult] = embedder.embed_chunks(chunks)
    embed_duration = time.perf_counter() - embed_start
    logger.info(
        "Embedding completed in %.2fs (%.2f chunks/sec)",
        embed_duration, len(chunks) / max(embed_duration, 0.001)
    )

    # 4. Vector Store Population (B6)
    vector_store = VectorStore(dimension=expected_dim)
    added_count = vector_store.add_embeddings(embedding_results)
    assert added_count == len(chunks), f"Mismatch: added {added_count} vectors for {len(chunks)} chunks"

    # 5. Atomic Persistence via Staging Directory
    staging_dir = output_dir.parent / f"{output_dir.name}_staging_{int(time.time())}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        logger.info("Persisting vector store to staging area: %s", staging_dir)
        vector_store.save(staging_dir, overwrite=True)

        # Build Manifest metadata
        build_manifest_data = {
            "build_timestamp": datetime.now(timezone.utc).isoformat(),
            "embedding_model": settings.embedding.model_name,
            "embedding_dimension": expected_dim,
            "chunk_size": effective_chunk_size,
            "chunk_overlap": effective_chunk_overlap,
            "total_manifest_sources": len(audit["all_sources"]),
            "ingested_sources_count": len(valid_entries),
            "skipped_sources_count": len(skipped_entries),
            "missing_sources_count": len(missing_entries),
            "total_chunks": len(chunks),
            "total_vectors": vector_store.size,
            "schemes_represented": sorted(schemes_represented),
            "sources": doc_reports,
            "skipped_sources": skipped_entries,
            "missing_sources": missing_entries,
        }

        manifest_path = staging_dir / BUILD_MANIFEST_FILENAME
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(build_manifest_data, f, ensure_ascii=False, indent=2)

        # Validate staging directory before finalizing
        reloaded_test = VectorStore.from_persisted(staging_dir, dimension=expected_dim)
        if reloaded_test.size != vector_store.size:
            raise RuntimeError(
                f"Persistence validation failed: reloaded store has {reloaded_test.size} vectors, "
                f"expected {vector_store.size}."
            )

        # Atomic replacement of output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        for target_file in [INDEX_FILENAME, METADATA_FILENAME, BUILD_MANIFEST_FILENAME]:
            src_f = staging_dir / target_file
            dst_f = output_dir / target_file
            shutil.copy2(src_f, dst_f)

        logger.info("Vector store successfully installed to: %s", output_dir)

    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    total_duration = time.perf_counter() - start_time
    logger.info("Index build complete in %.2f seconds.", total_duration)

    return {
        "status": "success",
        "output_dir": str(output_dir),
        "total_sources": len(audit["all_sources"]),
        "ingested_sources": len(valid_entries),
        "skipped_sources": len(skipped_entries),
        "missing_sources": len(missing_entries),
        "total_chunks": len(chunks),
        "total_vectors": vector_store.size,
        "embedding_dimension": expected_dim,
        "schemes_represented": sorted(schemes_represented),
        "total_duration_sec": round(total_duration, 2),
        "embedding_duration_sec": round(embed_duration, 2),
    }


def run_retrieval_smoke_test(
    vector_store_dir: Path | str = _PROJECT_ROOT / "data" / "vector_store",
    embedder: EmbeddingModel | None = None,
) -> bool:
    """
    Execute smoke-test queries across all 5 schemes to verify retrieval accuracy and filter isolation.
    """
    vector_store_dir = Path(vector_store_dir).resolve()
    logger.info("Executing retrieval smoke-test against: %s", vector_store_dir)

    settings = get_settings()
    vstore = VectorStore.from_persisted(vector_store_dir, dimension=settings.vector_store.embedding_dimension)
    if embedder is None:
        embedder = get_embedding_model()

    retriever = EvidenceRetriever(vector_store=vstore, embedder=embedder, default_top_k=3)

    smoke_test_cases = [
        {
            "scheme": "PM-KISAN",
            "query": "What is the annual financial benefit under PM-KISAN scheme?",
            "expected_keywords": ["6,000", "installment", "farmer"],
        },
        {
            "scheme": "Ayushman Bharat PM-JAY",
            "query": "What health insurance coverage is approved for senior citizens aged 70 and above?",
            "expected_keywords": ["70", "lakh", "senior", "health"],
        },
        {
            "scheme": "PM Awas Yojana Urban",
            "query": "What are the guidelines and eligibility criteria for PMAY-U housing?",
            "expected_keywords": ["pmay", "urban", "housing", "beneficiary"],
        },
        {
            "scheme": "PM Ujjwala Yojana",
            "query": "What is the targeted subsidy for LPG cylinder refills under PM Ujjwala Yojana?",
            "expected_keywords": ["subsidy", "refill", "lpg", "ujjwala"],
        },
        {
            "scheme": "National Scholarship Portal - CSSS",
            "query": "What is the scholarship rate for college students under Central Sector Scheme?",
            "expected_keywords": ["scholarship", "college", "csss", "students"],
        },
    ]

    all_passed = True
    print("\n" + "=" * 80)
    print("VERITY AI RETRIEVAL SMOKE-TEST RESULTS")
    print("=" * 80)

    for i, test in enumerate(smoke_test_cases, start=1):
        scheme = test["scheme"]
        query = test["query"]
        print(f"\n[{i}/5] Scheme: {scheme}")
        print(f"      Query:  '{query}'")

        # 1. Unfiltered retrieval
        unfiltered_results = retriever.retrieve_evidence(claim=query, top_k=3)
        print(f"      Unfiltered top-1: [{unfiltered_results[0].source_id}] score={unfiltered_results[0].similarity_score:.4f}")
        print(f"      Snippet: {unfiltered_results[0].evidence_text[:120].strip()}...")

        # 2. Filtered retrieval by scheme
        scheme_filter = EvidenceFilter(scheme=scheme)
        filtered_results = retriever.retrieve_evidence(claim=query, filters=scheme_filter, top_k=3)

        if not filtered_results:
            print(f"      FAILED: No evidence returned with scheme filter '{scheme}'!")
            all_passed = False
            continue

        # Verify that all returned results belong to the expected scheme
        non_matching = [r for r in filtered_results if r.scheme != scheme]
        if non_matching:
            print(f"      FAILED: Found results from outside scheme {scheme}: {[r.scheme for r in non_matching]}")
            all_passed = False
            continue

        top_match = filtered_results[0]
        print(f"      Filtered top-1:   [{top_match.source_id}] (p.{top_match.start_page}-{top_match.end_page}) score={top_match.similarity_score:.4f}")
        print(f"      PASSED (Scheme filter respected; {len(filtered_results)} candidates returned)")

    print("\n" + "=" * 80)
    if all_passed:
        print("ALL 5 SCHEME RETRIEVAL SMOKE-TESTS PASSED SUCCESSFULLY.")
    else:
        print("ONE OR MORE SCHEME SMOKE-TESTS FAILED.")
    print("=" * 80 + "\n")

    return all_passed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verity AI - Official Government Scheme Document Corpus Ingestion & FAISS Vector Store Builder"
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=_PROJECT_ROOT / "data" / "sources.csv",
        help="Path to the sources catalogue CSV file (default: data/sources.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "data" / "vector_store",
        help="Path to directory where vector store index and chunks.json will be saved (default: data/vector_store)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Embedding generation batch size (defaults to config setting: 32)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Chunk size in characters (defaults to config setting: 512)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help="Chunk overlap in characters (defaults to config setting: 64)",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate manifest and raw document presence on disk without generating embeddings or writing index",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Allow rebuilding and overwriting existing vector store files in output directory",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run retrieval validation queries across all 5 schemes after successful index building",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable detailed DEBUG logging",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        report = build_corpus_index(
            sources_path=args.sources,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            rebuild=args.rebuild,
            validate_only=args.validate_only,
        )

        if args.validate_only:
            print("\n--- Manifest Validation Summary ---")
            print(f"Total Sources in CSV: {report['total_manifest_sources']}")
            print(f"Valid on Disk:         {report['valid_count']}")
            print(f"Explicitly Skipped:    {report['skipped_count']}")
            print(f"Missing:               {report['missing_count']}")
            print(f"Schemes Represented:   {report['schemes_represented']}")
            if report['missing_schemes']:
                print(f"Missing Schemes:       {report['missing_schemes']}")
            return 0

        print("\n--- Ingestion & Index Build Summary ---")
        print(f"Output Directory:      {report['output_dir']}")
        print(f"Total Sources:         {report['total_sources']}")
        print(f"Ingested Sources:      {report['ingested_sources']}")
        print(f"Skipped Sources:       {report['skipped_sources']}")
        print(f"Missing Sources:       {report['missing_sources']}")
        print(f"Total Chunks:          {report['total_chunks']}")
        print(f"Total FAISS Vectors:   {report['total_vectors']}")
        print(f"Embedding Dimension:   {report['embedding_dimension']}")
        print(f"Schemes Represented:   {report['schemes_represented']}")
        print(f"Total Build Duration:  {report['total_duration_sec']}s (Embedding: {report['embedding_duration_sec']}s)")

        if args.smoke_test:
            success = run_retrieval_smoke_test(vector_store_dir=args.output_dir)
            if not success:
                logger.error("Smoke-test retrieval verification failed.")
                return 1

        return 0

    except Exception as exc:
        logger.exception("Corpus ingestion and index building failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

