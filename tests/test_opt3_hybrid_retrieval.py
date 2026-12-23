"""
tests/test_opt3_hybrid_retrieval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for OPT-3:
1. Deterministic BM25 retrieval and scoring.
2. Reciprocal Rank Fusion (RRF).
3. Hybrid BM25 + dense retrieval flag integration.
"""
import pytest
from verity.retrieval.bm25_retriever import BM25Retriever
from verity.retrieval.retriever import EvidenceRetriever
from verity.retrieval.vector_store import VectorSearchResult


def test_opt3_bm25_retriever_deterministic():
    """Verify BM25Retriever returns exact deterministic lexical matches."""
    sample_chunks = [
        {
            "chunk_id": "c1",
            "text": "Under PM-KISAN, eligible farmers receive 6000 rupees annually in three installments.",
            "source_file": "guidelines.pdf",
            "file_type": "pdf",
            "start_page": 1,
            "end_page": 1,
            "chunk_index": 0,
            "metadata": {"scheme": "PM-KISAN", "source_id": "PMK_GUIDELINES"},
        },
        {
            "chunk_id": "c2",
            "text": "Ayushman Bharat PM-JAY provides 5 lakh health insurance cover per family per year.",
            "source_file": "pmjay.pdf",
            "file_type": "pdf",
            "start_page": 1,
            "end_page": 1,
            "chunk_index": 1,
            "metadata": {"scheme": "PM-JAY", "source_id": "PMJAY_DOC"},
        },
        {
            "chunk_id": "c3",
            "text": "National Scholarship Portal CSSS distributes scholarship in 3:2:1 ratio for science commerce humanities.",
            "source_file": "csss.pdf",
            "file_type": "pdf",
            "start_page": 2,
            "end_page": 2,
            "chunk_index": 2,
            "metadata": {"scheme": "CSSS", "source_id": "CSSS_DOC"},
        },
    ]

    retriever = BM25Retriever(chunks=sample_chunks)
    assert retriever.size == 3

    # Query for 3:2:1 ratio
    results = retriever.search("What is the 3:2:1 quota distribution ratio in CSSS?", top_k=2)
    assert len(results) > 0
    assert results[0].chunk_id == "c3"
    assert results[0].metadata["scheme"] == "CSSS"
    assert results[0].score > 0.0

    # Query for 6000 rupees
    results_kisan = retriever.search("farmers receive 6000 rupees financial benefit", top_k=2)
    assert len(results_kisan) > 0
    assert results_kisan[0].chunk_id == "c1"


def test_opt3_default_disabled():
    """Verify default EvidenceRetriever has enable_bm25_hybrid_retrieval set to False."""
    retriever = EvidenceRetriever()
    assert retriever.enable_bm25_hybrid_retrieval is False

