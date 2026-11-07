"""
tests/test_config.py
~~~~~~~~~~~~~~~~~~~~
Tests for verity/config.py – Settings loading, priority hierarchy, and validation.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from verity.config import (
    APIConfig,
    DatabaseConfig,
    LLMConfig,
    RankingWeights,
    SearchConfig,
    Settings,
    _load_yaml,
    get_settings,
)
from verity.llm.gemini_client import GeminiClient


class TestRankingWeights:
    def test_valid_weights(self):
        w = RankingWeights(relevance=0.5, authority=0.3, recency=0.2)
        assert abs(w.relevance + w.authority + w.recency - 1.0) < 1e-6

    def test_invalid_weights_raise(self):
        with pytest.raises(ValueError, match="ranking weights must sum to 1.0"):
            RankingWeights(relevance=0.5, authority=0.4, recency=0.4)


class TestGetSettingsDefaults:
    def test_returns_settings_object(self):
        get_settings.cache_clear()
        s = get_settings()
        assert s.llm.temperature == 0.0

    def test_model_name_not_hardcoded(self):
        """Model name must come from YAML / env, never hardcoded."""
        get_settings.cache_clear()
        s = get_settings()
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

    def test_api_config_defaults(self):
        get_settings.cache_clear()
        s = get_settings()
        assert s.api.host == "0.0.0.0"
        assert s.api.port == 8000
        assert s.api.reload is False
        assert s.api.title == "Verity AI API"
        assert s.api.version == "0.1.0"
        assert "http://localhost:3000" in s.api.cors_origins
        assert "http://localhost:5173" in s.api.cors_origins

    def test_temporal_config_defaults(self):
        get_settings.cache_clear()
        s = get_settings()
        assert s.temporal.staleness_threshold_days == 365

    def test_search_config_defaults(self):
        get_settings.cache_clear()
        s = get_settings()
        assert s.search.max_results == 5
        assert s.search.search_depth == "advanced"

    def test_database_config_defaults(self):
        get_settings.cache_clear()
        s = get_settings()
        assert s.database.echo is False
        assert s.database.pool_size == 5
        assert s.database.max_overflow == 10

    def test_sensitive_keys_default_to_empty(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        monkeypatch.delenv("DATABASE_URL", raising=False)
        get_settings.cache_clear()
        s = Settings(_env_file=None)
        assert s.gemini_api_key == ""
        assert s.tavily_api_key == ""
        assert s.database_url == ""


class TestConfigHierarchyAndOverrides:
    def test_env_var_overrides_credentials(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key-123")
        monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key-456")
        monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://user:pass@host/db")

        get_settings.cache_clear()
        s = get_settings()
        assert s.gemini_api_key == "test-gemini-key-123"
        assert s.tavily_api_key == "test-tavily-key-456"
        assert s.database_url == "postgresql+asyncpg://user:pass@host/db"

    def test_nested_env_var_overrides_yaml(self, monkeypatch):
        """Nested config can be overridden with double-underscore prefix."""
        monkeypatch.setenv("RETRIEVAL__TOP_K", "45")
        monkeypatch.setenv("API__PORT", "9000")
        monkeypatch.setenv("SEARCH__MAX_RESULTS", "12")
        monkeypatch.setenv("DATABASE__POOL_SIZE", "20")

        get_settings.cache_clear()
        s = get_settings()
        assert s.retrieval.top_k == 45
        assert s.api.port == 9000
        assert s.search.max_results == 12
        assert s.database.pool_size == 20

    def test_env_file_loading(self, tmp_path):
        """Values in .env file are loaded when not in environment variables."""
        env_file = tmp_path / ".env.test"
        env_file.write_text(
            "GEMINI_API_KEY=from-env-file-gemini\n"
            "TAVILY_API_KEY=from-env-file-tavily\n"
            "DATABASE_URL=postgresql+asyncpg://envfile:pass@localhost/testdb\n",
            encoding="utf-8",
        )
        s = Settings(_env_file=env_file)
        assert s.gemini_api_key == "from-env-file-gemini"
        assert s.tavily_api_key == "from-env-file-tavily"
        assert s.database_url == "postgresql+asyncpg://envfile:pass@localhost/testdb"

    def test_priority_hierarchy(self, tmp_path, monkeypatch):
        """Verify: Environment Variable > .env file > YAML > Python Default."""
        # Create custom YAML with top_k = 30
        custom_yaml = tmp_path / "custom.yaml"
        custom_yaml.write_text("retrieval:\n  top_k: 30\n", encoding="utf-8")

        # Create custom .env with top_k = 40
        custom_env = tmp_path / ".env.custom"
        custom_env.write_text("RETRIEVAL__TOP_K=40\n", encoding="utf-8")

        # Case 1: YAML overrides default (20 -> 30)
        monkeypatch.delenv("RETRIEVAL__TOP_K", raising=False)
        s_yaml = Settings(_yaml_file=custom_yaml, _env_file=None)
        assert s_yaml.retrieval.top_k == 30

        # Case 2: .env overrides YAML (30 -> 40)
        s_env = Settings(_yaml_file=custom_yaml, _env_file=custom_env)
        assert s_env.retrieval.top_k == 40

        # Case 3: Actual environment variable overrides .env (40 -> 50)
        monkeypatch.setenv("RETRIEVAL__TOP_K", "50")
        s_os = Settings(_yaml_file=custom_yaml, _env_file=custom_env)
        assert s_os.retrieval.top_k == 50

    def test_custom_yaml_path(self, tmp_path):
        custom_yaml = tmp_path / "override.yaml"
        custom_yaml.write_text(
            "api:\n  port: 8888\nsearch:\n  max_results: 15\n",
            encoding="utf-8",
        )
        get_settings.cache_clear()
        s = get_settings(yaml_path=str(custom_yaml))
        assert s.api.port == 8888
        assert s.search.max_results == 15

    def test_nonexistent_yaml_falls_back_to_defaults(self, tmp_path):
        ghost_yaml = tmp_path / "does_not_exist.yaml"
        s = Settings(_yaml_file=ghost_yaml, _env_file=None)
        assert s.api.port == 8000
        assert s.search.max_results == 5

    def test_load_yaml_helper(self, tmp_path):
        yaml_file = tmp_path / "sample.yaml"
        yaml_file.write_text("key: value\n", encoding="utf-8")
        assert _load_yaml(yaml_file) == {"key": "value"}
        assert _load_yaml(tmp_path / "non_existent.yaml") == {}


class TestGeminiClientCompatibility:
    def test_gemini_client_missing_key_raises(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        get_settings.cache_clear()
        # Ensure settings has empty gemini_api_key
        with patch("verity.llm.gemini_client.get_settings") as mock_get_settings:
            mock_s = MagicMock()
            mock_s.gemini_api_key = ""
            mock_get_settings.return_value = mock_s
            with pytest.raises(EnvironmentError, match="GEMINI_API_KEY is not set"):
                GeminiClient()

    @patch("verity.llm.gemini_client.genai.Client")
    def test_gemini_client_reads_api_key(self, mock_client_cls, monkeypatch, tmp_path):
        monkeypatch.setenv("GEMINI_API_KEY", "mock-test-key-xyz")
        get_settings.cache_clear()

        client = GeminiClient(cache_dir=tmp_path / "cache")
        mock_client_cls.assert_called_once_with(api_key="mock-test-key-xyz")
        assert client._model == "gemini-2.0-flash"
