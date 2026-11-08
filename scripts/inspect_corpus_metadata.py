"""Inspect corpus metadata between data/sources.csv, build_manifest.json, and data/vector_store/chunks.json."""
import csv
import json
from pathlib import Path

sources_path = Path("data/sources.csv")
chunks_path = Path("data/vector_store/chunks.json")
manifest_path = Path("data/vector_store/build_manifest.json")

with open(sources_path, "r", encoding="utf-8") as f:
    sources = {row["source_id"]: row for row in csv.DictReader(f)}

print(f"Total sources in sources.csv: {len(sources)}")
for sid, s in sources.items():
    print(f"  {sid}: scheme={s.get('scheme')}, pub={s.get('published_date')}, eff={s.get('effective_date')}, sup={s.get('supersedes_source_id')}")

with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

print(f"\nManifest summary:")
print(f"  Embedding model: {manifest.get('embedding_model')}")
print(f"  Vector count: {manifest.get('vector_count')}")
print(f"  Chunk count: {manifest.get('chunk_count')}")
print(f"  Built at: {manifest.get('built_at') or manifest.get('created_at')}")

with open(chunks_path, "r", encoding="utf-8") as f:
    chunks_data = json.load(f)

if isinstance(chunks_data, dict):
    chunks = chunks_data.get("chunks", [])
    print(f"chunks.json format: version={chunks_data.get('version')}, dimension={chunks_data.get('dimension')}, count={chunks_data.get('count')}")
else:
    chunks = chunks_data

print(f"\nTotal chunks in chunks.json: {len(chunks)}")
print("Sample chunk keys:", list(chunks[0].keys()))

# Check differences between sources.csv and chunk metadata
diffs = []
fields_to_check = ["scheme", "source_url", "authority_tier", "published_date", "effective_date", "version_label", "supersedes_source_id", "file_path"]

chunks_by_source = {}
for i, chunk in enumerate(chunks):
    meta = chunk.get("metadata", {})
    sid = meta.get("source_id")
    chunks_by_source.setdefault(sid, []).append(i)

print(f"\nChunk distribution by source_id:")
for sid, c_indices in sorted(chunks_by_source.items()):
    sample_meta = chunks[c_indices[0]].get("metadata", {})
    canonical = sources.get(sid)
    print(f"  {sid}: {len(c_indices)} chunks | in sources.csv? {canonical is not None}")
    if canonical:
        for f in fields_to_check:
            c_val = sample_meta.get(f)
            s_val = canonical.get(f)
            # normalize empty strings / None
            c_str = "" if c_val is None else str(c_val).strip()
            s_str = "" if s_val is None else str(s_val).strip()
            if c_str != s_str:
                diffs.append({
                    "source_id": sid,
                    "field": f,
                    "chunk_value": c_val,
                    "source_csv_value": canonical.get(f),
                    "affected_chunks": len(c_indices),
                })

print(f"\nTotal field discrepancies found: {len(diffs)}")
for d in diffs:
    print(f"  [{d['source_id']}] field '{d['field']}': chunk has {d['chunk_value']!r} vs sources.csv has {d['source_csv_value']!r} ({d['affected_chunks']} chunks)")
