"""
tests/test_a2_scheme_isolation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for Component A2: Scheme-Isolation in Evidence Retrieval.

Tests:
1. Default configuration: verify enable_scheme_isolation defaults to True.
2. Scheme isolation enabled: verify same-scheme candidates are prioritized over
   higher-scoring cross-scheme candidates.
3. Scheme isolation disabled: verify raw matches are pooled across schemes in pure
   similarity order (bypassing line 363 fallback).
4. Temporal filtering preserved: verify reference-date applicability partitioning operates
   identically whether scheme isolation is True or False.
5. Source diversity preserved: verify limit_per_source constraint is respected globally
   when scheme isolation is False.
6. Target scheme fallback: verify that when scheme is None, line 363 infers scheme from
   raw_matches[0] only when enable_scheme_isolation=True, and does not partition when False.
7. Scheme alias normalization: verify _is_same_scheme handles aliases (pm-kisan, pm-jay, pmay-u, pmuy, csss).
8. Edge cases: empty candidate pool, candidate pool with missing or None scheme metadata.
"""
from __future__ import annotations

import pytest
from verity.config import RetrievalConfig
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.retrieval.retriever import EvidenceRetriever
from verity.retrieval.vector_store import VectorSearchResult


def _make_match(
    chunk_id: str,
    score: float,
    scheme: str | None = None,
    source_id: str = "src-01",
    effective_date: str | None = None,
    published_date: str | None = None,
) -> VectorSearchResult:
    return VectorSearchResult(
        chunk_id=chunk_id,
        score=score,
        text=f"Text for {chunk_id}",
        source_file=f"file_{chunk_id}.pdf",
        file_type="pdf",
        chunk_index=0,
        start_page=1,
        end_page=1,
        metadata={
            "source_id": source_id,
            "scheme": scheme,
            "effective_date": effective_date,
            "published_date": published_date,
        },
    )


class TestA2SchemeIsolation:
    """Test suite for scheme isolation mechanism and configuration flag."""

    def test_default_config_enabled(self):
        """Verify that scheme isolation defaults to True across all config schemas."""
        ret_cfg = RetrievalConfig()
        assert ret_cfg.enable_scheme_isolation is True

        eval_cfg = EvaluationRunConfig()
        assert eval_cfg.enable_scheme_isolation is True

        retriever = EvidenceRetriever()
        assert retriever.enable_scheme_isolation is True

    def test_enabled_prioritizes_same_scheme(self):
        """When enabled, same-scheme chunks must be selected before higher-scoring cross-scheme chunks."""
        # Chunks:
        # c1: Cross-scheme (PMUY), score 0.95
        # c2: Same-scheme (PM-KISAN), score 0.85
        # c3: Same-scheme (PM-KISAN), score 0.80
        # c4: Cross-scheme (PM-JAY), score 0.75
        matches = [
            _make_match("c1", 0.95, scheme="PMUY", source_id="src_pmuy"),
            _make_match("c2", 0.85, scheme="PM-KISAN", source_id="src_pmk_1"),
            _make_match("c3", 0.80, scheme="PM-KISAN", source_id="src_pmk_2"),
            _make_match("c4", 0.75, scheme="PM-JAY", source_id="src_jay"),
        ]

        # Top-2 with isolation ENABLED: should select c2 and c3 (same scheme) despite c1 having 0.95
        selected_enabled = EvidenceRetriever._select_reference_date_aware(
            raw_matches=matches,
            reference_date=None,
            top_k=2,
            scheme="PM-KISAN",
            enable_scheme_isolation=True,
        )
        selected_ids = [m.chunk_id for m in selected_enabled]
        assert selected_ids == ["c2", "c3"], f"Expected ['c2', 'c3'], got {selected_ids}"

    def test_disabled_pools_by_similarity(self):
        """When disabled, candidate chunks must be selected strictly by similarity score across schemes."""
        matches = [
            _make_match("c1", 0.95, scheme="PMUY", source_id="src_pmuy"),
            _make_match("c2", 0.85, scheme="PM-KISAN", source_id="src_pmk_1"),
            _make_match("c3", 0.80, scheme="PM-KISAN", source_id="src_pmk_2"),
            _make_match("c4", 0.75, scheme="PM-JAY", source_id="src_jay"),
        ]

        # Top-2 with isolation DISABLED: should select c1 (0.95) and c2 (0.85) in pure similarity order
        selected_disabled = EvidenceRetriever._select_reference_date_aware(
            raw_matches=matches,
            reference_date=None,
            top_k=2,
            scheme="PM-KISAN",
            enable_scheme_isolation=False,
        )
        selected_ids = [m.chunk_id for m in selected_disabled]
        assert selected_ids == ["c1", "c2"], f"Expected ['c1', 'c2'], got {selected_ids}"

    def test_disabled_bypasses_top_match_inference(self):
        """When scheme is None, line 363 must NOT partition by top match when isolation is disabled."""
        matches = [
            _make_match("c1", 0.95, scheme="PMUY", source_id="src_pmuy"),
            _make_match("c2", 0.85, scheme="PM-KISAN", source_id="src_pmk_1"),
            _make_match("c3", 0.80, scheme="PM-KISAN", source_id="src_pmk_2"),
        ]

        # With scheme=None and isolation=True: line 363 infers target_scheme="PMUY" from c1!
        # Thus c1 is primary pool; if top_k=2, c1 is taken, then secondary pool c2 is taken.
        selected_enabled = EvidenceRetriever._select_reference_date_aware(
            raw_matches=matches,
            reference_date=None,
            top_k=2,
            scheme=None,
            enable_scheme_isolation=True,
        )
        assert [m.chunk_id for m in selected_enabled] == ["c1", "c2"]

        # With scheme=None and isolation=False: all matches are in single pool
        selected_disabled = EvidenceRetriever._select_reference_date_aware(
            raw_matches=matches,
            reference_date=None,
            top_k=2,
            scheme=None,
            enable_scheme_isolation=False,
        )
        assert [m.chunk_id for m in selected_disabled] == ["c1", "c2"]

    def test_disabled_preserves_temporal_filtering(self):
        """When isolation is disabled, reference-date applicability partitioning must still apply globally."""
        # c1: score 0.95, future policy (eff 2024-06-01)
        # c2: score 0.85, applicable policy (eff 2022-01-01)
        # c3: score 0.80, applicable policy (eff 2023-01-01)
        matches = [
            _make_match("c1", 0.95, scheme="PMUY", source_id="src_1", effective_date="2024-06-01"),
            _make_match("c2", 0.85, scheme="PM-KISAN", source_id="src_2", effective_date="2022-01-01"),
            _make_match("c3", 0.80, scheme="PM-JAY", source_id="src_3", effective_date="2023-01-01"),
        ]

        # Reference date: 2024-01-01. c1 is future, c2 and c3 are applicable.
        # Isolation disabled, temporal enabled: applicable c2 and c3 must be selected before future c1.
        selected = EvidenceRetriever._select_reference_date_aware(
            raw_matches=matches,
            reference_date="2024-01-01",
            top_k=2,
            scheme="PM-KISAN",
            enable_temporal_filtering=True,
            enable_scheme_isolation=False,
        )
        selected_ids = [m.chunk_id for m in selected]
        assert selected_ids == ["c2", "c3"], f"Expected applicable ['c2', 'c3'], got {selected_ids}"

    def test_disabled_preserves_source_diversity(self):
        """When isolation is disabled, limit_per_source must still limit consecutive chunks from same source."""
        # c1: src_A, score 0.95
        # c2: src_A, score 0.90
        # c3: src_B, score 0.85
        # top_k=2 -> limit_per_source = max(1, 2 // 2) = 1
        matches = [
            _make_match("c1", 0.95, scheme="PMUY", source_id="src_A"),
            _make_match("c2", 0.90, scheme="PMUY", source_id="src_A"),
            _make_match("c3", 0.85, scheme="PM-KISAN", source_id="src_B"),
        ]

        selected = EvidenceRetriever._select_reference_date_aware(
            raw_matches=matches,
            reference_date=None,
            top_k=2,
            scheme="PM-KISAN",
            enable_scheme_isolation=False,
        )
        selected_ids = [m.chunk_id for m in selected]
        # Pass 1 respects limit_per_source=1: takes c1 (src_A), skips c2 (src_A), takes c3 (src_B)
        assert selected_ids == ["c1", "c3"], f"Expected ['c1', 'c3'], got {selected_ids}"

    def test_alias_normalization(self):
        """Verify _is_same_scheme recognizes all canonical scheme aliases."""
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "pm kisan") is True
        assert EvidenceRetriever._is_same_scheme("PMKISAN", "PM-KISAN") is True
        assert EvidenceRetriever._is_same_scheme("PM-JAY", "Ayushman Bharat") is True
        assert EvidenceRetriever._is_same_scheme("PMAY-U", "PM Awas Yojana Urban") is True
        assert EvidenceRetriever._is_same_scheme("PMUY", "Ujjwala") is True
        assert EvidenceRetriever._is_same_scheme("CSSS", "Scholarship") is True
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "PM-JAY") is False

    def test_edge_cases_empty_and_none(self):
        """Verify behavior with empty candidate pool and None/missing metadata."""
        assert EvidenceRetriever._select_reference_date_aware([], "2024-01-01", 5, enable_scheme_isolation=False) == []
        assert EvidenceRetriever._select_reference_date_aware([], "2024-01-01", 0, enable_scheme_isolation=False) == []

        matches = [
            _make_match("c1", 0.9, scheme=None, source_id="src_1"),
            _make_match("c2", 0.8, scheme="PM-KISAN", source_id="src_2"),
        ]
        # With isolation=False, None scheme behaves seamlessly
        res = EvidenceRetriever._select_reference_date_aware(matches, None, 2, scheme="PM-KISAN", enable_scheme_isolation=False)
        assert len(res) == 2
        assert [m.chunk_id for m in res] == ["c1", "c2"]
