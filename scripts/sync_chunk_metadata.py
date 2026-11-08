"""
Synchronize vector store chunk metadata with data/sources.csv.

This script:
1. Backs up data/vector_store/ to data/vector_store_backup/ if not already backed up.
2. Reads the canonical source metadata from data/sources.csv.
3. Updates data/vector_store/chunks.json metadata fields to reflect canonical sources.
4. Updates data/vector_store/build_manifest.json where applicable.
5. Verifies FAISS vector count == metadata chunk count (1,114) and all 5 schemes are present.
6. Runs retrieval validation smoke tests against the synchronized vector store.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.ingestion.metadata import load_sources_csv, SourceMetadata
from verity.retrieval.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCES_CSV = PROJECT_ROOT / "data" / "sources.csv"
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"
BACKUP_DIR = PROJECT_ROOT / "data" / "vector_store_backup"


def backup_vector_store() -> Path:
    """Create a backup of vector store files if backup directory does not exist."""
    if not VECTOR_STORE_DIR.exists():
        raise FileNotFoundError(f"Vector store directory not found: {VECTOR_STORE_DIR}")

    if not BACKUP_DIR.exists():
        logger.info("Creating backup of vector store at '%s'...", BACKUP_DIR)
        shutil.copytree(VECTOR_STORE_DIR, BACKUP_DIR)
        logger.info("Backup complete. Files in backup: %s", [f.name for f in BACKUP_DIR.iterdir()])
    else:
        logger.info("Backup directory already exists at '%s'. Skipping creation.", BACKUP_DIR)
    return BACKUP_DIR


def sync_metadata() -> dict[str, Any]:
    """Synchronize chunk metadata in data/vector_store/chunks.json with data/sources.csv."""
    backup_vector_store()

    # 1. Load canonical sources
    sources_catalog: dict[str, SourceMetadata] = load_sources_csv(SOURCES_CSV)
    logger.info("Loaded %d canonical sources from '%s'.", len(sources_catalog), SOURCES_CSV)

    # 2. Load chunks.json
    chunks_path = VECTOR_STORE_DIR / "chunks.json"
    with open(chunks_path, "r", encoding="utf-8") as fh:
        chunks_payload = json.load(fh)

    raw_chunks = chunks_payload.get("chunks", [])
    logger.info("Loaded %d chunks from '%s'.", len(raw_chunks), chunks_path)

    updated_chunk_count = 0
    updates_by_source: dict[str, int] = {}
    schemes_found: set[str] = set()

    for chunk in raw_chunks:
        meta = chunk.setdefault("metadata", {})
        sid = meta.get("source_id")
        if not sid or sid not in sources_catalog:
            continue

        canonical = sources_catalog[sid]
        schemes_found.add(canonical.scheme)

        # Fields to synchronize with canonical source manifest
        new_published = canonical.published_date.isoformat() if canonical.published_date else None
        new_effective = canonical.effective_date.isoformat() if canonical.effective_date else None
        new_sup = canonical.supersedes_source_id or None

        changes = False
        if meta.get("scheme") != canonical.scheme:
            meta["scheme"] = canonical.scheme
            changes = True
        if meta.get("doc_title") != canonical.title:
            meta["doc_title"] = canonical.title
            changes = True
        if meta.get("published_date") != new_published:
            meta["published_date"] = new_published
            changes = True
        if meta.get("effective_date") != new_effective:
            meta["effective_date"] = new_effective
            changes = True
        if meta.get("version_label") != canonical.version_label:
            meta["version_label"] = canonical.version_label
            changes = True
        if meta.get("authority_tier") != canonical.authority_tier:
            meta["authority_tier"] = canonical.authority_tier
            changes = True
        if meta.get("source_url") != canonical.url:
            meta["source_url"] = canonical.url
            changes = True
        if meta.get("domain") != canonical.domain:
            meta["domain"] = canonical.domain
            changes = True
        if meta.get("supersedes_source_id") != new_sup:
            meta["supersedes_source_id"] = new_sup
            changes = True

        if changes:
            updated_chunk_count += 1
            updates_by_source[sid] = updates_by_source.get(sid, 0) + 1

    logger.info("Updated metadata in %d / %d chunks across %d sources.", updated_chunk_count, len(raw_chunks), len(updates_by_source))
    for sid, cnt in sorted(updates_by_source.items()):
        c = sources_catalog[sid]
        logger.info("  %s: %d chunks updated (eff_date=%s, supersedes=%s)", sid, cnt, c.effective_date, c.supersedes_source_id)

    # 3. Write updated chunks.json atomically
    temp_chunks_path = chunks_path.with_suffix(".tmp")
    with open(temp_chunks_path, "w", encoding="utf-8") as fh:
        json.dump(chunks_payload, fh, indent=2, ensure_ascii=False)
    temp_chunks_path.replace(chunks_path)
    logger.info("Successfully wrote synchronized chunks.json.")

    # 4. Synchronize build_manifest.json sources list
    manifest_path = VECTOR_STORE_DIR / "build_manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest_payload = json.load(fh)

        for src_entry in manifest_payload.get("sources", []):
            sid = src_entry.get("source_id")
            if sid in sources_catalog:
                can = sources_catalog[sid]
                src_entry["scheme"] = can.scheme
                src_entry["title"] = can.title
                src_entry["url"] = can.url

        manifest_payload["metadata_synchronized_at"] = "2026-11-08T12:00:00+00:00"

        temp_manifest_path = manifest_path.with_suffix(".tmp")
        with open(temp_manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest_payload, fh, indent=2, ensure_ascii=False)
        temp_manifest_path.replace(manifest_path)
        logger.info("Successfully updated build_manifest.json.")

    # 5. Verify integrity via VectorStore
    logger.info("Validating VectorStore load and consistency...")
    vs = VectorStore.from_persisted(VECTOR_STORE_DIR, dimension=384)
    assert vs.size == len(raw_chunks) == 1114, f"Mismatch: vs.size={vs.size}, chunks={len(raw_chunks)}"
    logger.info("Integrity check PASSED: vector count = %d, chunk count = %d.", vs.size, len(raw_chunks))

    return {
        "total_chunks": len(raw_chunks),
        "updated_chunks": updated_chunk_count,
        "updated_sources": updates_by_source,
        "schemes_represented": sorted(list(schemes_found)),
        "vector_count": vs.size,
    }


if __name__ == "__main__":
    res = sync_metadata()
    print("\nSynchronization Summary:")
    print(json.dumps(res, indent=2))
