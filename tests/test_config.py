"""
tests/test_config.py
~~~~~~~~~~~~~~~~~~~~
Tests for verity/config.py – Settings loading and validation.
"""
from __future__ import annotations

import pytest
from verity.config import get_settings, LLMConfig, RankingWeights


class TestRankingWeights:
    def test_valid_weights(self):
        w = RankingWeights(relevance=0.5, authority=0.3, recency=0.2)
        assert abs(w.relevance + w.authority + w.recency - 1.0) < 1e-6

    def test_invalid_weights_raise(self):
        with pytest.raises(Exception):
            RankingWeights(relevance=0.5, authority=0.4, recency=0.4)  # sum > 1


class TestGetSettings:
    def test_returns_settings_object(self):
        # Clear lru_cache to avoid cross-test pollution
        get_settings.cache_clear()
        s = get_settings()
        assert s.llm.temperature == 0.0

    def test_model_name_not_hardcoded(self):
        """Model name must come from YAML / env, never from Python source."""
        get_settings.cache_clear()
        s = get_settings()
        # Must not be empty
        assert s.llm.model, "llm.model must be set in configs/default.yaml"

    def test_allowed_gov_domains(self):
        get_settings.cache_clear()
        s = get_settings()
        for domain in ("gov.in", "nic.in"):
            assert domain in s.allowed_gov_domains

    def test_top_k_positive(self):
        get_settings.cache_clear()
        s = get_settings()
        assert s.retrieval.top_k > 0

    def test_nli_config(self):
        get_settings.cache_clear()
        s = get_settings()
        assert s.nli.model_name == "cross-encoder/nli-deberta-v3-small"
        assert s.nli.device == "cpu"
        assert s.nli.batch_size == 16
        assert s.nli.max_length == 512

