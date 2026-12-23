"""scripts/build_c5_corpus.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.5.4: Build independently versioned expanded knowledge corpus C5
and derived FAISS vector store (`data/vector_store_c5/`).

Preserves the original frozen C4 corpus (`data/sources.csv`,
`data/vector_store/faiss.index`, `data/vector_store/chunks.json`) bit-for-bit.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import faiss
import numpy as np

PROJECT_ROOT = Path("d:/Verity AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.ingestion.chunker import chunk_document
from verity.ingestion.cleaner import clean_document
from verity.ingestion.embedder import EmbeddingModel
from verity.ingestion.loader import load_document


NEW_SOURCES = [
    {
        "source_id": "PMJAY_BE_IDENTIFICATION_2022",
        "scheme": "Ayushman Bharat PM-JAY",
        "title": "AB PM-JAY Guidelines on Process of Beneficiary Identification",
        "url": "https://cdnbbsr.s3waas.gov.in/s3169779d3852b32ce8b1a1724dbf5217d/uploads/2022/05/2022051092.pdf",
        "domain": "cdnbbsr.s3waas.gov.in",
        "doc_type": "pdf",
        "published_date": "unknown",
        "effective_date": "unknown",
        "version_label": "NHA Beneficiary Identification Guidelines (hosted May 2022)",
        "supersedes_source_id": "",
        "downloaded_date": "2026-11-28",
        "file_path": "data/corpus_versions/C5/documents/PMJAY_BE_IDENTIFICATION_2022.pdf",
        "authority_tier": "1",
        "publishing_authority": "National Health Authority (hosted via Ayushman Bharat Haryana SHA / S3WaaS)",
        "justification": "Fills missing PM-JAY beneficiary identification, SECC 2011, and entitlement verification rules.",
        "notes": "Official NHA guideline PDF (16 pages) acquired via ayushmanbharat.haryana.gov.in.",
    },
    {
        "source_id": "PMJAY_PORTABILITY_2022",
        "scheme": "Ayushman Bharat PM-JAY",
        "title": "AB PM-JAY / PMRSSM Guidelines for Portability of Services",
        "url": "https://cdnbbsr.s3waas.gov.in/s3169779d3852b32ce8b1a1724dbf5217d/uploads/2022/05/2022051083.pdf",
        "domain": "cdnbbsr.s3waas.gov.in",
        "doc_type": "pdf",
        "published_date": "unknown",
        "effective_date": "unknown",
        "version_label": "NHA Portability Guidelines",
        "supersedes_source_id": "",
        "downloaded_date": "2026-11-28",
        "file_path": "data/corpus_versions/C5/documents/PMJAY_PORTABILITY_2022.pdf",
        "authority_tier": "1",
        "publishing_authority": "National Health Authority (hosted via Ayushman Bharat Haryana SHA / S3WaaS)",
        "justification": "Establishes inter-state portability of cashless hospitalization under AB PM-JAY.",
        "notes": "Official NHA portability guideline PDF (2 pages).",
    },
    {
        "source_id": "PMJAY_CLAIM_SETTLEMENT_2022",
        "scheme": "Ayushman Bharat PM-JAY",
        "title": "AB PM-JAY / PMRSSM Guidelines on Claim Settlement",
        "url": "https://cdnbbsr.s3waas.gov.in/s3169779d3852b32ce8b1a1724dbf5217d/uploads/2022/05/2022051079-1.pdf",
        "domain": "cdnbbsr.s3waas.gov.in",
        "doc_type": "pdf",
        "published_date": "unknown",
        "effective_date": "unknown",
        "version_label": "NHA Claim Settlement Guidelines",
        "supersedes_source_id": "",
        "downloaded_date": "2026-11-28",
        "file_path": "data/corpus_versions/C5/documents/PMJAY_CLAIM_SETTLEMENT_2022.pdf",
        "authority_tier": "1",
        "publishing_authority": "National Health Authority (hosted via Ayushman Bharat Haryana SHA / S3WaaS)",
        "justification": "Covers cashless claim settlement, turnaround times, and reimbursement rules.",
        "notes": "Official NHA claim settlement guideline PDF (4 pages).",
    },
    {
        "source_id": "PMJAY_HOSPITAL_TXN_2022",
        "scheme": "Ayushman Bharat PM-JAY",
        "title": "AB PM-JAY / PMRSSM Guidelines on Processes for Hospital Transaction",
        "url": "https://cdnbbsr.s3waas.gov.in/s3169779d3852b32ce8b1a1724dbf5217d/uploads/2022/05/2022051095-1.pdf",
        "domain": "cdnbbsr.s3waas.gov.in",
        "doc_type": "pdf",
        "published_date": "unknown",
        "effective_date": "unknown",
        "version_label": "NHA Hospital Transaction Guidelines",
        "supersedes_source_id": "",
        "downloaded_date": "2026-11-28",
        "file_path": "data/corpus_versions/C5/documents/PMJAY_HOSPITAL_TXN_2022.pdf",
        "authority_tier": "1",
        "publishing_authority": "National Health Authority (hosted via Ayushman Bharat Haryana SHA / S3WaaS)",
        "justification": "Covers pre-authorization, hospitalization workflow, and package rules.",
        "notes": "Official NHA hospital transaction guideline PDF (10 pages).",
    },
    {
        "source_id": "PMJAY_GRIEVANCE_2022",
        "scheme": "Ayushman Bharat PM-JAY",
        "title": "AB PM-JAY Grievance Redressal Guidelines (January 2019)",
        "url": "https://cdnbbsr.s3waas.gov.in/s3169779d3852b32ce8b1a1724dbf5217d/uploads/2022/05/2022051099.pdf",
        "domain": "cdnbbsr.s3waas.gov.in",
        "doc_type": "pdf",
        "published_date": "2019-01",
        "effective_date": "2019-01",
        "version_label": "January 2019",
        "supersedes_source_id": "",
        "downloaded_date": "2026-11-28",
        "file_path": "data/corpus_versions/C5/documents/PMJAY_GRIEVANCE_2022.pdf",
        "authority_tier": "1",
        "publishing_authority": "National Health Authority (hosted via Ayushman Bharat Haryana SHA / S3WaaS)",
        "justification": "Covers beneficiary grievance redressal mechanisms and institutional hierarchy.",
        "notes": "Official NHA grievance redressal guideline PDF (19 pages).",
    },
    {
        "source_id": "PMJAY_PIB_UHC_NOTE",
        "scheme": "Ayushman Bharat PM-JAY",
        "title": "PIB Backgrounder: Progressing Towards Universal Health Coverage (AB PM-JAY)",
        "url": "https://www.pib.gov.in/PressNoteDetails.aspx?NoteId=160081&ModuleId=3&reg=3&lang=1",
        "domain": "www.pib.gov.in",
        "doc_type": "html",
        "published_date": "2026-09-22",
        "effective_date": "2018-09-23",
        "version_label": "PIB Backgrounder Sep 2026",
        "supersedes_source_id": "",
        "downloaded_date": "2026-11-28",
        "file_path": "data/corpus_versions/C5/documents/PMJAY_PIB_UHC_NOTE.html",
        "authority_tier": "1",
        "publishing_authority": "Press Information Bureau, Government of India",
        "justification": "Comprehensive official explainer covering 10.74 Cr to 12 Cr expansion, Rs. 5 lakh cover, secondary/tertiary care, and ASHA/AWW inclusion.",
        "notes": "Verified PIB Press Note 160081.",
    },
    {
        "source_id": "PMJAY_PIB_EXPANSION",
        "scheme": "Ayushman Bharat PM-JAY",
        "title": "Update on AB PM-JAY: Cashless Hospital Admissions and Coverage",
        "url": "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2294278&reg=3&lang=1",
        "domain": "www.pib.gov.in",
        "doc_type": "html",
        "published_date": "2026-08-04",
        "effective_date": "2026-08-04",
        "version_label": "PIB Update Aug 2026",
        "supersedes_source_id": "",
        "downloaded_date": "2026-11-28",
        "file_path": "data/corpus_versions/C5/documents/PMJAY_PIB_EXPANSION.html",
        "authority_tier": "1",
        "publishing_authority": "Press Information Bureau / Ministry of Health and Family Welfare",
        "justification": "Official MoHFW update on Rs. 5 lakh coverage, beneficiary base, and administrative ministry details.",
        "notes": "Verified PIB PRID 2294278.",
    },
    {
        "source_id": "PMJAY_PIB_OVERVIEW",
        "scheme": "Ayushman Bharat PM-JAY",
        "title": "Update on Ayushman Bharat Pradhan Mantri Jan Arogya Yojana (AB PM-JAY)",
        "url": "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2290627&reg=3&lang=1",
        "domain": "www.pib.gov.in",
        "doc_type": "html",
        "published_date": "2026-07-28",
        "effective_date": "2026-07-28",
        "version_label": "PIB Update Jul 2026",
        "supersedes_source_id": "",
        "downloaded_date": "2026-11-28",
        "file_path": "data/corpus_versions/C5/documents/PMJAY_PIB_OVERVIEW.html",
        "authority_tier": "1",
        "publishing_authority": "Press Information Bureau / Ministry of Health and Family Welfare",
        "justification": "Official MoHFW update on pan-India implementation, 12 crore families, and eligibility.",
        "notes": "Verified PIB PRID 2290627.",
    },
    {
        "source_id": "PMUY_ABOUT_PORTAL",
        "scheme": "PM Ujjwala Yojana",
        "title": "PMUY Official Portal: About Pradhan Mantri Ujjwala Yojana",
        "url": "https://www.pmuy.gov.in/about.html",
        "domain": "www.pmuy.gov.in",
        "doc_type": "html",
        "published_date": "unknown",
        "effective_date": "2016-05",
        "version_label": "Official Portal Overview",
        "supersedes_source_id": "",
        "downloaded_date": "2026-11-28",
        "file_path": "data/corpus_versions/C5/documents/PMUY_ABOUT_PORTAL.html",
        "authority_tier": "1",
        "publishing_authority": "Ministry of Petroleum and Natural Gas (MoPNG)",
        "justification": "Core PMUY objectives, eligibility, financial assistance, and phased rollout details.",
        "notes": "Verified official pmuy.gov.in About HTML.",
    },
    {
        "source_id": "PMUY_PIB_SUBSIDY_2025",
        "scheme": "PM Ujjwala Yojana",
        "title": "Cabinet approves continuation of Targeted Subsidy for PMUY Consumers for 2025-26",
        "url": "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2154117&reg=48&lang=2",
        "domain": "www.pib.gov.in",
        "doc_type": "html",
        "published_date": "2025-08-08",
        "effective_date": "2025-04-01",
        "version_label": "Targeted Subsidy FY 2025-26",
        "supersedes_source_id": "",
        "downloaded_date": "2026-11-28",
        "file_path": "data/corpus_versions/C5/documents/PMUY_PIB_SUBSIDY_2025.html",
        "authority_tier": "1",
        "publishing_authority": "Press Information Bureau / Cabinet",
        "justification": "Provides full HTML text of Rs. 300/cylinder targeted subsidy and refill cap details.",
        "notes": "Verified PIB PRID 2154117.",
    },
    {
        "source_id": "PMUY_PIB_UJJWALA2_2021",
        "scheme": "PM Ujjwala Yojana",
        "title": "PM to launch Ujjwala 2.0 on 10th August 2021",
        "url": "https://www.pib.gov.in/PressReleasePage.aspx?PRID=1743813&reg=3&lang=1",
        "domain": "www.pib.gov.in",
        "doc_type": "html",
        "published_date": "2021-08-08",
        "effective_date": "2021-08-10",
        "version_label": "Ujjwala 2.0 Launch",
        "supersedes_source_id": "",
        "downloaded_date": "2026-11-28",
        "file_path": "data/corpus_versions/C5/documents/PMUY_PIB_UJJWALA2_2021.html",
        "authority_tier": "1",
        "publishing_authority": "Press Information Bureau / Prime Minister's Office",
        "justification": "Official launch details for Ujjwala 2.0 migrant self-declaration, free first refill, and hotplate.",
        "notes": "Verified PIB PRID 1743813.",
    },
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    c5_dir = PROJECT_ROOT / "data" / "corpus_versions" / "C5"
    vs_c5_dir = PROJECT_ROOT / "data" / "vector_store_c5"
    vs_c5_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read original C4 sources.csv and write C5 sources.csv
    c4_sources_path = PROJECT_ROOT / "data" / "sources.csv"
    with open(c4_sources_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        c4_rows = list(reader)

    c5_rows = list(c4_rows)
    for src in NEW_SOURCES:
        c5_rows.append({k: src.get(k, "") for k in fieldnames})

    c5_sources_path = c5_dir / "sources.csv"
    with open(c5_sources_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(c5_rows)
    print(f"Wrote C5 sources.csv with {len(c5_rows)} rows (C4={len(c4_rows)}, new={len(NEW_SOURCES)}).")

    # 2. Load frozen C4 FAISS index & chunks.json
    c4_index = faiss.read_index(str(PROJECT_ROOT / "data" / "vector_store" / "faiss.index"))
    with open(PROJECT_ROOT / "data" / "vector_store" / "chunks.json", "r", encoding="utf-8") as f:
        c4_chunks_payload = json.load(f)
    c4_chunks = c4_chunks_payload["chunks"]
    assert c4_index.ntotal == len(c4_chunks), "C4 index/chunk mismatch!"
    dim = c4_index.d
    print(f"Loaded C4 index: ntotal={c4_index.ntotal}, dim={dim}")

    # Reconstruct C4 vectors verbatim
    c4_vectors = np.zeros((c4_index.ntotal, dim), dtype=np.float32)
    for i in range(c4_index.ntotal):
        c4_vectors[i] = c4_index.reconstruct(i)

    # 3. Process new C5 documents sequentially
    new_chunk_objects = []
    new_chunk_dicts = []
    acq_records = []

    existing_chunk_ids = {c["chunk_id"] for c in c4_chunks}
    existing_texts = {c["text"].strip() for c in c4_chunks}

    for src in NEW_SOURCES:
        fpath = PROJECT_ROOT / src["file_path"]
        file_hash = sha256_file(fpath)
        try:
            loaded = load_document(fpath)
            cleaned = clean_document(loaded)
            chunks = chunk_document(cleaned)
            extraction_status = "SUCCESS"
        except Exception as e:
            chunks = []
            extraction_status = f"FAILED: {e}"

        added_chunks = 0
        skipped_empty = 0
        for ch in chunks:
            txt = ch.text.strip()
            if not txt:
                skipped_empty += 1
                continue
            cid = ch.chunk_id
            if cid in existing_chunk_ids:
                cid = hashlib.sha256(f"{src['source_id']}::{ch.chunk_index}".encode("utf-8")).hexdigest()
            existing_chunk_ids.add(cid)

            meta = {
                "source_id": src["source_id"],
                "scheme": src["scheme"],
                "doc_title": src["title"],
                "published_date": src["published_date"] if src["published_date"] != "unknown" else None,
                "effective_date": src["effective_date"] if src["effective_date"] != "unknown" else None,
                "version_label": src["version_label"],
                "authority_tier": int(src["authority_tier"]),
                "source_url": src["url"],
                "domain": src["domain"],
                "supersedes_source_id": src["supersedes_source_id"] or None,
                "source_file": str(fpath),
                "file_type": src["doc_type"],
                "chunk_index": ch.chunk_index,
                "start_page": ch.start_page,
                "end_page": ch.end_page,
            }
            new_chunk_dicts.append({
                "chunk_id": cid,
                "text": txt,
                "source_file": str(fpath),
                "file_type": src["doc_type"],
                "start_page": ch.start_page,
                "end_page": ch.end_page,
                "chunk_index": ch.chunk_index,
                "metadata": meta,
            })
            new_chunk_objects.append(txt)
            added_chunks += 1

        acq_records.append({
            "source_id": src["source_id"],
            "official_title": src["title"],
            "scheme": src["scheme"],
            "official_url": src["url"],
            "publishing_authority": src["publishing_authority"],
            "doc_type": src["doc_type"],
            "published_date": src["published_date"],
            "effective_date": src["effective_date"],
            "authority_tier": int(src["authority_tier"]),
            "version_label": src["version_label"],
            "supersedes_source_id": src["supersedes_source_id"] or None,
            "acquisition_date": src["downloaded_date"],
            "sha256": file_hash,
            "file_size_bytes": fpath.stat().st_size,
            "local_file_path": src["file_path"],
            "extraction_status": extraction_status,
            "ingestion_status": "INDEXED" if added_chunks > 0 else "SKIPPED",
            "chunks_indexed": added_chunks,
            "skipped_empty_chunks": skipped_empty,
            "justification": src["justification"],
        })
        print(f"  {src['source_id']:30s} -> {added_chunks:3d} chunks")

    # 4. Embed new chunks in conservative batches (batch_size=16)
    print(f"Embedding {len(new_chunk_objects)} new chunks with intfloat/multilingual-e5-small (batch_size=16)...")
    embedder = EmbeddingModel(model_name="intfloat/multilingual-e5-small", batch_size=16, normalize_embeddings=True, device="cpu")
    passages = [f"passage: {t}" for t in new_chunk_objects]
    new_vectors = embedder._get_model().encode(
        passages,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    assert np.all(np.isfinite(new_vectors)), "Non-finite embeddings detected!"
    assert new_vectors.shape == (len(new_chunk_dicts), dim), f"Shape mismatch: {new_vectors.shape}"

    # Free embedder RAM
    del embedder
    gc.collect()

    # 5. Build C5 FAISS index & chunks.json
    all_vectors = np.vstack([c4_vectors, new_vectors])
    all_chunks = c4_chunks + new_chunk_dicts

    c5_index = faiss.IndexFlatIP(dim)
    c5_index.add(all_vectors)
    assert c5_index.ntotal == len(all_chunks), "C5 vector/chunk count mismatch!"

    faiss.write_index(c5_index, str(vs_c5_dir / "faiss.index"))
    c5_chunks_payload = {
        "version": "C5",
        "dimension": dim,
        "count": len(all_chunks),
        "chunks": all_chunks,
    }
    with open(vs_c5_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(c5_chunks_payload, f, indent=2, ensure_ascii=False)

    # Validation stats
    dup_texts = sum(1 for c in new_chunk_dicts if c["text"].strip() in existing_texts)
    c4_scheme_counts = Counter(c["metadata"].get("scheme") for c in c4_chunks)
    c5_scheme_counts = Counter(c["metadata"].get("scheme") for c in all_chunks)

    index_manifest = {
        "corpus_version": "C5",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": "intfloat/multilingual-e5-small",
        "faiss_index_type": "IndexFlatIP",
        "dimension": dim,
        "c4_preserved_vectors": c4_index.ntotal,
        "new_c5_vectors": len(new_chunk_dicts),
        "total_vectors": c5_index.ntotal,
        "total_chunks": len(all_chunks),
        "vector_to_chunk_alignment": c5_index.ntotal == len(all_chunks),
        "unique_chunk_ids": len({c["chunk_id"] for c in all_chunks}) == len(all_chunks),
        "empty_chunks_count": sum(1 for c in all_chunks if not c["text"].strip()),
        "exact_duplicate_passages_with_c4": dup_texts,
        "faiss_index_sha256": sha256_file(vs_c5_dir / "faiss.index"),
        "chunks_json_sha256": sha256_file(vs_c5_dir / "chunks.json"),
    }
    with open(vs_c5_dir / "index_manifest.json", "w", encoding="utf-8") as f:
        json.dump(index_manifest, f, indent=2)

    acq_manifest = {
        "corpus_version": "C5",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_new_sources": len(acq_records),
        "sources": acq_records,
    }
    with open(c5_dir / "acquisition_manifest.json", "w", encoding="utf-8") as f:
        json.dump(acq_manifest, f, indent=2)
    with open(PROJECT_ROOT / "research" / "reports" / "step_10_5_4_new_source_manifest.json", "w", encoding="utf-8") as f:
        json.dump(acq_manifest, f, indent=2)

    corpus_comp = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "c4_registered_sources": len(c4_rows),
        "c5_registered_sources": len(c5_rows),
        "c4_indexed_documents": len({c["metadata"].get("source_id") for c in c4_chunks}),
        "c5_indexed_documents": len({c["metadata"].get("source_id") for c in all_chunks}),
        "c4_total_chunks": len(c4_chunks),
        "c5_total_chunks": len(all_chunks),
        "net_new_chunks": len(new_chunk_dicts),
        "chunks_by_scheme_c4": dict(c4_scheme_counts),
        "chunks_by_scheme_c5": dict(c5_scheme_counts),
        "validation": index_manifest,
    }
    with open(c5_dir / "corpus_manifest.json", "w", encoding="utf-8") as f:
        json.dump(corpus_comp, f, indent=2)
    with open(PROJECT_ROOT / "research" / "reports" / "step_10_5_4_corpus_comparison.json", "w", encoding="utf-8") as f:
        json.dump(corpus_comp, f, indent=2)

    print(f"DONE! C5 total chunks: {len(all_chunks)} (C4={len(c4_chunks)} + {len(new_chunk_dicts)} new)")
    print("C5 scheme counts:", dict(c5_scheme_counts))


if __name__ == "__main__":
    main()

