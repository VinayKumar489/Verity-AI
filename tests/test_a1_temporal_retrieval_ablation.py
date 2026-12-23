"""
tests/test_a1_temporal_retrieval_ablation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Focused unit and regression tests for Step 9.2.11.3:
Controlled A1 Temporal Retrieval Ablation.
"""
from __future__ import annotations

import pytest
from verity.config import RetrievalConfig
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.retrieval.retriever import EvidenceRetriever
from verity.retrieval.vector_store import VectorSearchResult


def _make_search_result(
    chunk_id: str,
    source_id: str,
    effective_date: str,
    score: float,
    doc_title: str = "Test Doc",
) -> VectorSearchResult:
    return VectorSearchResult(
        chunk_id=chunk_id,
        text=f"Sample text for {chunk_id}",
        score=score,
        source_file=f"{source_id}.pdf",
        file_type="pdf",
        start_page=1,
        end_page=1,
        chunk_index=0,
        metadata={
            "source_id": source_id,
            "document_title": doc_title,
            "effective_date": effective_date,
            "published_date": effective_date,
            "authority_tier": 1,
        },
    )


def test_default_config_invariants():
    """Verify default configurations preserve A0 reference behavior (temporal filtering enabled)."""
    retrieval_cfg = RetrievalConfig()
    assert retrieval_cfg.enable_temporal_retrieval_filtering is True, (
        "Default RetrievalConfig must have enable_temporal_retrieval_filtering=True"
    )

    eval_cfg = EvaluationRunConfig()
    assert eval_cfg.enable_temporal_retrieval_filtering is True, (
        "Default EvaluationRunConfig must have enable_temporal_retrieval_filtering=True"
    )


def test_configuration_fingerprints_divergence(monkeypatch):
    """Verify that disabling temporal retrieval filtering alters semantic configuration fingerprint."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")

    a0_cfg = EvaluationRunConfig(top_n_evidence=3, compact_schema=True, enable_temporal_retrieval_filtering=True)
    runner_a0 = EvaluationRunner(config=a0_cfg)
    fp_a0 = runner_a0.get_configuration_fingerprint()
    assert fp_a0["fingerprint_hash"] == "ecc66bcea2705ef7", (
        f"A0 reference fingerprint must be 'ecc66bcea2705ef7', got {fp_a0['fingerprint_hash']}"
    )

    a1_cfg = EvaluationRunConfig(top_n_evidence=3, compact_schema=True, enable_temporal_retrieval_filtering=False)
    runner_a1 = EvaluationRunner(config=a1_cfg)
    fp_a1 = runner_a1.get_configuration_fingerprint()
    assert fp_a1["fingerprint_hash"] == "20753965a186e5ac", (
        f"A1 fingerprint must be '20753965a186e5ac', got {fp_a1['fingerprint_hash']}"
    )
    assert fp_a1["enable_temporal_retrieval_filtering"] is False


def test_a0_temporal_partitioning_demotes_postdated_candidate():
    """Under A0 (enable_temporal_filtering=True), post-dated candidates are demoted to contextual slots."""
    matches = [
        _make_search_result("chk-future", "SRC_FUTURE", "2024-09-01", score=0.95),
        _make_search_result("chk-historical", "SRC_HIST", "2021-01-01", score=0.80),
    ]

    # Reference date is 2022-01-01 -> chk-future is post-dated (> 2022-01-01)
    selected_top1 = EvidenceRetriever._select_reference_date_aware(
        raw_matches=matches,
        reference_date="2022-01-01",
        top_k=1,
        enable_temporal_filtering=True,
    )
    assert len(selected_top1) == 1
    # Under A0, the historical match is selected despite lower similarity score
    assert selected_top1[0].chunk_id == "chk-historical"
    assert selected_top1[0].score == 0.80

    selected_top2 = EvidenceRetriever._select_reference_date_aware(
        raw_matches=matches,
        reference_date="2022-01-01",
        top_k=2,
        enable_temporal_filtering=True,
    )
    assert len(selected_top2) == 2
    assert selected_top2[0].chunk_id == "chk-historical"
    assert selected_top2[1].chunk_id == "chk-future"


def test_a1_disabled_temporal_partitioning_selects_by_pure_similarity():
    """Under A1 (enable_temporal_filtering=False), post-dated candidates compete solely on similarity."""
    matches = [
        _make_search_result("chk-future", "SRC_FUTURE", "2024-09-01", score=0.95),
        _make_search_result("chk-historical", "SRC_HIST", "2021-01-01", score=0.80),
    ]

    selected_top1 = EvidenceRetriever._select_reference_date_aware(
        raw_matches=matches,
        reference_date="2022-01-01",
        top_k=1,
        enable_temporal_filtering=False,
    )
    assert len(selected_top1) == 1
    # Under A1, future match wins purely on similarity (0.95 > 0.80)
    assert selected_top1[0].chunk_id == "chk-future"
    assert selected_top1[0].score == 0.95

    selected_top2 = EvidenceRetriever._select_reference_date_aware(
        raw_matches=matches,
        reference_date="2022-01-01",
        top_k=2,
        enable_temporal_filtering=False,
    )
    assert len(selected_top2) == 2
    assert selected_top2[0].chunk_id == "chk-future"
    assert selected_top2[1].chunk_id == "chk-historical"


def test_retriever_instance_propagates_flag():
    """Verify that EvidenceRetriever initializes and preserves enable_temporal_retrieval_filtering."""
    retriever_default = EvidenceRetriever()
    assert retriever_default.enable_temporal_retrieval_filtering is True

    retriever_a1 = EvidenceRetriever(enable_temporal_retrieval_filtering=False)
    assert retriever_a1.enable_temporal_retrieval_filtering is False
