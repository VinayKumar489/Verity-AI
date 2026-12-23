"""
tests/test_a4_1_scheme_alias.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit and regression tests for Step 9.2.11.8:
Component A4.1 – Runtime Scheme Alias Normalization.

Covers:
1. Enabled mode: canonical names, known aliases, substring matching.
2. Disabled mode: exact equality, case/whitespace handling, rejection of acronyms,
   substrings, and alias expansion.
3. Missing & malformed metadata: None, empty strings, whitespace-only, unknown schemes.
4. Candidate pool partitioning: primary vs secondary pool routing in _select_reference_date_aware.
5. Configuration propagation: RetrievalConfig, EvaluationRunConfig, EvidenceRetriever.
6. Fingerprint & resume compatibility: semantic fingerprint divergence and resume rejection.
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from verity.config import RetrievalConfig, get_settings
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig, ExecutionStatus
from verity.retrieval.retriever import EvidenceRetriever
from verity.retrieval.vector_store import VectorSearchResult


def _make_match(
    chunk_id: str,
    score: float,
    scheme: str | None = None,
    source_id: str = "src_1",
) -> VectorSearchResult:
    return VectorSearchResult(
        chunk_id=chunk_id,
        score=score,
        text=f"Sample text passage for {chunk_id} under scheme {scheme}.",
        source_file=f"file_{chunk_id}.pdf",
        file_type="pdf",
        chunk_index=0,
        start_page=1,
        end_page=1,
        metadata={
            "source_id": source_id,
            "scheme": scheme,
            "doc_title": f"Title for {chunk_id}",
            "published_date": "2020-01-01",
            "effective_date": "2020-01-01",
        },
    )


# ── 1. Enabled Mode Tests ─────────────────────────────────────────────────────

class TestEnabledMode:
    """Verifies that when enable_alias_normalization=True, all existing matching behaviors are preserved."""

    def test_canonical_names_match(self):
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "PM-KISAN", enable_alias_normalization=True) is True
        assert EvidenceRetriever._is_same_scheme("Ayushman Bharat PM-JAY", "Ayushman Bharat PM-JAY", enable_alias_normalization=True) is True
        assert EvidenceRetriever._is_same_scheme("PM Awas Yojana Urban", "PM Awas Yojana Urban", enable_alias_normalization=True) is True
        assert EvidenceRetriever._is_same_scheme("PM Ujjwala Yojana", "PM Ujjwala Yojana", enable_alias_normalization=True) is True
        assert EvidenceRetriever._is_same_scheme("National Scholarship Portal - CSSS", "National Scholarship Portal - CSSS", enable_alias_normalization=True) is True

    def test_default_argument_preserves_enabled_behavior(self):
        """Calling without enable_alias_normalization must default to True (backward compatibility)."""
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "pm kisan") is True
        assert EvidenceRetriever._is_same_scheme("PMAY-U", "PM Awas Yojana Urban") is True
        assert EvidenceRetriever._is_same_scheme("PMUY", "Ujjwala") is True
        assert EvidenceRetriever._is_same_scheme("CSSS", "Scholarship") is True

    def test_known_aliases_expand_bidirectionally(self):
        # PM-KISAN
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "pm kisan", enable_alias_normalization=True) is True
        assert EvidenceRetriever._is_same_scheme("PMKISAN", "PM-KISAN", enable_alias_normalization=True) is True
        # PM-JAY
        assert EvidenceRetriever._is_same_scheme("PM-JAY", "Ayushman Bharat", enable_alias_normalization=True) is True
        assert EvidenceRetriever._is_same_scheme("pmjay", "PM-JAY", enable_alias_normalization=True) is True
        # PMAY-U
        assert EvidenceRetriever._is_same_scheme("PMAY-U", "PM Awas Yojana Urban", enable_alias_normalization=True) is True
        assert EvidenceRetriever._is_same_scheme("pmayu", "pm awas urban", enable_alias_normalization=True) is True
        # PMUY
        assert EvidenceRetriever._is_same_scheme("PMUY", "PM Ujjwala", enable_alias_normalization=True) is True
        assert EvidenceRetriever._is_same_scheme("ujjwala", "PMUY", enable_alias_normalization=True) is True
        # CSSS
        assert EvidenceRetriever._is_same_scheme("CSSS", "Scholarship", enable_alias_normalization=True) is True
        assert EvidenceRetriever._is_same_scheme("nsp", "CSSS", enable_alias_normalization=True) is True

    def test_substring_matches_when_enabled(self):
        # "pm-jay" is a substring of "ayushman bharat pm-jay"
        assert EvidenceRetriever._is_same_scheme("ayushman bharat pm-jay", "pm-jay", enable_alias_normalization=True) is True
        assert EvidenceRetriever._is_same_scheme("pm-jay", "ayushman bharat pm-jay", enable_alias_normalization=True) is True

    def test_distinct_canonical_schemes_do_not_match(self):
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "PM-JAY", enable_alias_normalization=True) is False
        assert EvidenceRetriever._is_same_scheme("PM Awas Yojana Urban", "PM Ujjwala Yojana", enable_alias_normalization=True) is False
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "National Scholarship Portal - CSSS", enable_alias_normalization=True) is False


# ── 2. Disabled Mode Tests ────────────────────────────────────────────────────

class TestDisabledMode:
    """Verifies that when enable_alias_normalization=False, only exact equality matches."""

    def test_canonical_exact_names_match(self):
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "PM-KISAN", enable_alias_normalization=False) is True
        assert EvidenceRetriever._is_same_scheme("PM Awas Yojana Urban", "PM Awas Yojana Urban", enable_alias_normalization=False) is True

    def test_case_insensitivity_preserved(self):
        assert EvidenceRetriever._is_same_scheme("pm-kisan", "PM-KISAN", enable_alias_normalization=False) is True
        assert EvidenceRetriever._is_same_scheme("PM AWAS YOJANA URBAN", "pm awas yojana urban", enable_alias_normalization=False) is True

    def test_leading_trailing_whitespace_stripped(self):
        assert EvidenceRetriever._is_same_scheme("  PM-KISAN  ", "PM-KISAN", enable_alias_normalization=False) is True
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "\tpm-kisan\n", enable_alias_normalization=False) is True

    def test_acronyms_do_not_match_expanded_canonical_names(self):
        # PMAY-U vs PM Awas Yojana Urban
        assert EvidenceRetriever._is_same_scheme("PMAY-U", "PM Awas Yojana Urban", enable_alias_normalization=False) is False
        assert EvidenceRetriever._is_same_scheme("PM Awas Yojana Urban", "PMAY-U", enable_alias_normalization=False) is False
        # PMUY vs PM Ujjwala Yojana
        assert EvidenceRetriever._is_same_scheme("PMUY", "PM Ujjwala Yojana", enable_alias_normalization=False) is False
        # CSSS vs National Scholarship Portal - CSSS (fails because not exact equality)
        assert EvidenceRetriever._is_same_scheme("CSSS", "National Scholarship Portal - CSSS", enable_alias_normalization=False) is False
        # PM-JAY vs Ayushman Bharat PM-JAY
        assert EvidenceRetriever._is_same_scheme("PM-JAY", "Ayushman Bharat PM-JAY", enable_alias_normalization=False) is False

    def test_generic_substrings_do_not_match(self):
        assert EvidenceRetriever._is_same_scheme("pm", "PM-KISAN", enable_alias_normalization=False) is False
        assert EvidenceRetriever._is_same_scheme("urban", "PM Awas Yojana Urban", enable_alias_normalization=False) is False
        assert EvidenceRetriever._is_same_scheme("scholarship", "National Scholarship Portal - CSSS", enable_alias_normalization=False) is False
        assert EvidenceRetriever._is_same_scheme("ujjwala", "PM Ujjwala Yojana", enable_alias_normalization=False) is False

    def test_similar_distinct_names_do_not_match(self):
        assert EvidenceRetriever._is_same_scheme("PM Awas Yojana", "PM Awas Yojana Urban", enable_alias_normalization=False) is False
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "PM-KISAN Maandhan", enable_alias_normalization=False) is False


# ── 3. Missing and Malformed Metadata Tests ───────────────────────────────────

class TestMissingAndMalformedMetadata:
    """Verifies deterministic, safe handling of None, empty, whitespace-only, and unknown inputs."""

    @pytest.mark.parametrize("enabled", [True, False])
    def test_none_values_return_false(self, enabled):
        assert EvidenceRetriever._is_same_scheme(None, "PM-KISAN", enable_alias_normalization=enabled) is False
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", None, enable_alias_normalization=enabled) is False
        assert EvidenceRetriever._is_same_scheme(None, None, enable_alias_normalization=enabled) is False

    @pytest.mark.parametrize("enabled", [True, False])
    def test_empty_strings_return_false(self, enabled):
        assert EvidenceRetriever._is_same_scheme("", "PM-KISAN", enable_alias_normalization=enabled) is False
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "", enable_alias_normalization=enabled) is False
        assert EvidenceRetriever._is_same_scheme("", "", enable_alias_normalization=enabled) is False

    @pytest.mark.parametrize("enabled", [True, False])
    def test_whitespace_only_strings_return_false(self, enabled):
        assert EvidenceRetriever._is_same_scheme("   ", "PM-KISAN", enable_alias_normalization=enabled) is False
        assert EvidenceRetriever._is_same_scheme("PM-KISAN", "\t\n", enable_alias_normalization=enabled) is False
        assert EvidenceRetriever._is_same_scheme("   ", "   ", enable_alias_normalization=enabled) is False

    @pytest.mark.parametrize("enabled", [True, False])
    def test_unknown_schemes(self, enabled):
        assert EvidenceRetriever._is_same_scheme("Unknown-Scheme-X", "PM-KISAN", enable_alias_normalization=enabled) is False
        # Unknown matches itself under exact match
        assert EvidenceRetriever._is_same_scheme("Unknown-Scheme-X", "Unknown-Scheme-X", enable_alias_normalization=enabled) is True


# ── 4. Candidate Pool Partitioning Integration Tests ─────────────────────────

class TestCandidatePoolPartitioning:
    """Verifies that _select_reference_date_aware correctly routes candidates based on the switch."""

    def test_acronym_routes_to_primary_when_enabled(self):
        # Raw matches in descending similarity: cross-scheme c2 has higher score (0.95) than same-scheme c1 (0.90)
        matches = [
            _make_match("c2", 0.95, scheme="PM-KISAN"),
            _make_match("c1", 0.90, scheme="PM Awas Yojana Urban"),
        ]
        # Query specifies acronym "PMAY-U".
        # Because alias expansion is enabled, c1 matches PMAY-U and is promoted to primary_pool!
        # Thus c1 is selected over c2 despite c2 having higher raw similarity.
        selected = EvidenceRetriever._select_reference_date_aware(
            raw_matches=matches,
            reference_date="2024-01-01",
            top_k=1,
            scheme="PMAY-U",
            enable_scheme_isolation=True,
            enable_runtime_scheme_alias_normalization=True,
        )
        assert len(selected) == 1
        assert selected[0].chunk_id == "c1"  # PMAY-U matched PM Awas Yojana Urban into primary_pool

    def test_acronym_routes_to_secondary_when_disabled(self):
        # Same descending matches: c2 (0.95) vs c1 (0.90)
        matches = [
            _make_match("c2", 0.95, scheme="PM-KISAN"),
            _make_match("c1", 0.90, scheme="PM Awas Yojana Urban"),
        ]
        # Query specifies acronym "PMAY-U", but alias expansion is disabled.
        # Neither matches "PMAY-U" exactly, so primary_pool is empty.
        # Both chunks remain in secondary_pool, so raw similarity score order (c2 first) prevails!
        selected = EvidenceRetriever._select_reference_date_aware(
            raw_matches=matches,
            reference_date="2024-01-01",
            top_k=1,
            scheme="PMAY-U",
            enable_scheme_isolation=True,
            enable_runtime_scheme_alias_normalization=False,
        )
        assert len(selected) == 1
        assert selected[0].chunk_id == "c2"  # c1 was not in primary pool; c2 won on similarity


# ── 5. Configuration, Propagation, and Fingerprint Tests ──────────────────────

class TestConfigurationAndFingerprint:
    """Verifies configuration defaults, propagation, and fingerprint hash divergence."""

    @pytest.fixture(autouse=True)
    def clean_settings(self):
        get_settings.cache_clear()
        yield
        get_settings.cache_clear()

    def test_retrieval_config_default_true(self):
        cfg = RetrievalConfig()
        assert cfg.enable_runtime_scheme_alias_normalization is True

    def test_evaluation_run_config_default_true(self):
        eval_cfg = EvaluationRunConfig()
        assert eval_cfg.enable_runtime_scheme_alias_normalization is True

    def test_retriever_initialization_defaults_and_explicit(self):
        r_default = EvidenceRetriever()
        assert r_default.enable_runtime_scheme_alias_normalization is True

        r_disabled = EvidenceRetriever(enable_runtime_scheme_alias_normalization=False)
        assert r_disabled.enable_runtime_scheme_alias_normalization is False

    def test_fingerprint_divergence_when_disabled(self):
        runner_a0 = EvaluationRunner(config=EvaluationRunConfig(enable_runtime_scheme_alias_normalization=True))
        runner_a41 = EvaluationRunner(config=EvaluationRunConfig(enable_runtime_scheme_alias_normalization=False))

        fp_a0 = runner_a0.get_configuration_fingerprint()
        fp_a41 = runner_a41.get_configuration_fingerprint()

        assert fp_a0["enable_runtime_scheme_alias_normalization"] is True
        assert fp_a41["enable_runtime_scheme_alias_normalization"] is False

        # Fingerprint hash MUST be different
        hash_a0 = fp_a0["fingerprint_hash"]
        hash_a41 = fp_a41["fingerprint_hash"]
        assert hash_a0 != hash_a41, f"Fingerprint hashes must diverge: {hash_a0} == {hash_a41}"

    def test_eval_runner_service_instantiates_retriever_with_switch(self):
        """Verifies that runner.service creates an EvidenceRetriever reflecting the disabled switch."""
        runner_disabled = EvaluationRunner(config=EvaluationRunConfig(enable_runtime_scheme_alias_normalization=False))
        service = runner_disabled.service
        retriever = service.evidence_retriever
        assert retriever.enable_runtime_scheme_alias_normalization is False

    def test_resume_validation_rejects_fingerprint_mismatch(self, tmp_path: Path):
        """Resume logic must reject an output file whose fingerprint hash differs."""
        runner_a0 = EvaluationRunner(config=EvaluationRunConfig(enable_runtime_scheme_alias_normalization=True))
        fp_a0 = runner_a0.get_configuration_fingerprint()

        # Create a mock output file recorded with A0 fingerprint
        out_file = tmp_path / "eval_results.jsonl"
        mock_record = {
            "case_id": "BENCH-PMK-001",
            "split": "DEV",
            "execution_status": ExecutionStatus.SUCCESS.value,
            "predicted_category": "SUPPORTED",
            "configuration_fingerprint": fp_a0,
        }
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(json.dumps(mock_record) + "\n")

        # Now attempt to resume using A4.1 configuration (disabled)
        runner_a41 = EvaluationRunner(
            config=EvaluationRunConfig(
                output_path=out_file,
                resume=True,
                enable_runtime_scheme_alias_normalization=False,
            )
        )

        with pytest.raises(ValueError, match="Configuration fingerprint mismatch on resume"):
            runner_a41.run_evaluation(records=[])
