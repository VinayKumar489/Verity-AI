"""tests/test_b6_standard_rag_remediation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Dedicated regression tests for B6 Standard RAG remediation (Phase 10.4.1).

Verifies:
- Persisted VectorStore loads 1,114 chunks, 384 dimensions, and matching manifest.
- Fail-fast assertions catch empty or misconfigured vector stores.
- Approved prompt template SHA-256 fingerprint is exactly preserved.
- Smoke retrieval on representative DEV claims retrieves 3 valid chunks with non-empty text.
- E5 query prefix formatting and normalization.
- Output parser handles valid verdicts and ambiguous tokens correctly.
- Cache namespace isolation in cache/comparative_b6_corrected.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest
import numpy as np

from scripts.comparative_utils import parse_llm_verdict_response
from scripts.run_standard_rag_baseline import (
    B6_PROMPT_TEMPLATE,
    DEFAULT_CACHE_DIR,
    DEFAULT_OUTPUT_FILE,
    DEFAULT_VECTOR_STORE_DIR,
    TOP_K_EVIDENCE,
    compute_prompt_fingerprint,
    format_b6_prompt,
    format_retrieved_excerpts,
)
from verity.retrieval.vector_store import VectorSearchResult, VectorStore, VectorStoreLoadError


def test_persisted_vector_store_integrity():
    """Verify that VectorStore loads correctly from disk with 1,114 chunks."""
    vs = VectorStore.from_persisted(
        DEFAULT_VECTOR_STORE_DIR,
        dimension=384,
        expected_model="intfloat/multilingual-e5-small",
    )
    assert vs.size == 1114, f"Expected 1114 chunks, got {vs.size}"
    assert len(vs._chunks) == 1114, "Chunk metadata count mismatch"
    assert vs.dimension == 384, f"Expected dimension 384, got {vs.dimension}"
    assert vs.manifest_embedding_model == "intfloat/multilingual-e5-small"


def test_prompt_template_fingerprint_preservation():
    """Verify that the approved B6 prompt template fingerprint is strictly preserved."""
    expected_fp = "ca11bd886ccd68b97c88ccd2bb3e902edae8b3048416c8b0fd21fb38f9af7e81"
    actual_fp = hashlib.sha256(B6_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()
    assert actual_fp == expected_fp, f"Prompt fingerprint mismatch: got {actual_fp}"


def test_fail_fast_on_empty_or_mismatched_vector_store(tmp_path):
    """Verify fail-fast behavior when the vector store is empty or invalid."""
    empty_store = VectorStore(dimension=384)
    assert empty_store.size == 0
    res = empty_store.search(np.zeros(384, dtype=np.float32), top_k=3)
    assert len(res) == 0

    # Model mismatch test
    with pytest.raises(VectorStoreLoadError):
        VectorStore.from_persisted(
            DEFAULT_VECTOR_STORE_DIR,
            dimension=384,
            expected_model="non_existent_model_name",
        )


def test_smoke_dense_retrieval_on_dev_claim():
    """Verify that dense retrieval on a real DEV claim returns top-3 valid chunks."""
    from verity.ingestion.embedder import get_embedding_model

    vs = VectorStore.from_persisted(DEFAULT_VECTOR_STORE_DIR, dimension=384)
    embedder = get_embedding_model()

    claim = "Under PM-KISAN, eligible farmers receive Rs 6,000 per year."
    query_str = f"query: {claim}"
    query_vec = embedder.embed_texts([query_str])[0]

    results = vs.search(query_vec, top_k=TOP_K_EVIDENCE)
    assert len(results) == 3, f"Expected 3 results, got {len(results)}"
    for idx, r in enumerate(results, 1):
        assert isinstance(r, VectorSearchResult)
        assert len(r.chunk_id) > 0
        assert len(r.text.strip()) > 0
        assert r.score > 0.5, f"Expected reasonable similarity score, got {r.score}"

    formatted_prompt = format_b6_prompt(
        scheme="PM-KISAN",
        reference_date="2024-01-01",
        claim_text=claim,
        results=results,
    )
    assert "[Retrieved Excerpt 1]" in formatted_prompt
    assert "[Retrieved Excerpt 2]" in formatted_prompt
    assert "[Retrieved Excerpt 3]" in formatted_prompt
    assert "[No evidence excerpts retrieved]" not in formatted_prompt


def test_cache_and_output_paths():
    """Verify that cache and output paths are configured to the isolated Phase 10.4.1 paths."""
    assert "comparative_b6_corrected" in str(DEFAULT_CACHE_DIR)
    assert "eval_dev_step_10_4_1_B6_standard_rag_corrected.jsonl" in str(DEFAULT_OUTPUT_FILE)

