"""
tests/test_ollama_llm.py
~~~~~~~~~~~~~~~~~~~~~~~~
Unit and integration tests for Step 9.2.5 Ollama LLM provider integration:
- BaseLLMClient interface compliance.
- OllamaClient initialization, configuration, and caching.
- Unstructured text generation.
- Structured JSON and schema response format handling.
- Error handling: connection errors, invalid model (404), timeout, server errors (500), malformed JSON.
- Provider factory dispatch and switching.
- Integration with C1 Extractor, C2 Classifier, C4 Matcher.
- Complete evidence-index coverage and rejection/repair behavior.
- Backward compatibility with Gemini and Groq.
- Optional live integration test guarded by reachability check.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from verity.claims.classifier import ClaimCategory, ClaimClassifier
from verity.claims.extractor import ClaimExtractor
from verity.claims.matcher import ClaimEvidenceMatcher, MatchRelationship
from verity.config import Settings, get_settings
from verity.evaluation.eval_runner import EvaluationRunner
from verity.llm.base import (
    BaseLLMClient,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMError,
    LLMInvalidModelError,
    LLMResponseParsingError,
    LLMTimeoutError,
)
from verity.llm.factory import get_llm_client
from verity.llm.gemini_client import GeminiClient
from verity.llm.groq_client import GroqClient
from verity.llm.ollama_client import OllamaClient
from verity.retrieval.retriever import EvidenceResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_httpx_post(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Mock httpx.Client.post to prevent live network calls during unit tests."""
    mock_post = MagicMock()
    monkeypatch.setattr(httpx.Client, "post", mock_post)
    return mock_post


def _is_ollama_reachable() -> bool:
    """Helper to detect if local Ollama daemon is running."""
    try:
        with httpx.Client(timeout=1.0) as client:
            resp = client.get("http://localhost:11434/api/version")
            return resp.status_code == 200
    except Exception:
        return False


# ── 1 & 2: Interface & Initialization Tests ───────────────────────────────────

def test_ollama_client_inherits_base_interface(tmp_path: Path) -> None:
    """Verify OllamaClient implements BaseLLMClient interface."""
    client = OllamaClient(
        model="qwen3:4b-instruct-2507-q4_K_M",
        base_url="http://localhost:11434",
        cache_dir=tmp_path / "cache",
    )
    assert isinstance(client, BaseLLMClient)
    assert client.provider == "ollama"
    assert client.model_name == "qwen3:4b-instruct-2507-q4_K_M"
    assert client.base_url == "http://localhost:11434"
    assert "OllamaClient" in repr(client)
    assert "qwen3:4b-instruct-2507-q4_K_M" in repr(client)


def test_gemini_and_groq_backward_compatibility(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify GeminiClient and GroqClient retain interface compliance and functionality."""
    monkeypatch.setenv("GEMINI_API_KEY", "mock-gemini-key")
    with patch("google.genai.Client"):
        gemini = GeminiClient(cache_dir=tmp_path / "gemini_cache")
        assert isinstance(gemini, BaseLLMClient)
        assert gemini.provider == "gemini"

    groq = GroqClient(api_key="gsk_test12345", cache_dir=tmp_path / "groq_cache")
    assert isinstance(groq, BaseLLMClient)
    assert groq.provider == "groq"


# ── 3: Text & JSON Generation (Mocked) ────────────────────────────────────────

def test_ollama_text_generation_success(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify successful plain text generation when json_mode=False."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "model": "qwen3:4b-instruct-2507-q4_K_M",
        "message": {"role": "assistant", "content": "PM-KISAN is an income support scheme."},
        "done": True,
        "prompt_eval_count": 25,
        "eval_count": 12,
        "total_duration": 1500000000,
    }
    mock_httpx_post.return_value = mock_response

    client = OllamaClient(cache_dir=tmp_path / "cache")
    result = client.generate(
        prompt="Describe PM-KISAN.",
        json_mode=False,
        system_instruction="Be concise.",
    )

    assert result == "PM-KISAN is an income support scheme."
    assert client.last_usage.get("prompt_eval_count") == 25
    assert client.last_usage.get("eval_count") == 12

    # Check request payload structure sent to /api/chat
    called_kwargs = mock_httpx_post.call_args.kwargs
    payload = called_kwargs.get("json", {})
    assert payload["model"] == "qwen3:4b-instruct-2507-q4_K_M"
    assert len(payload["messages"]) == 2
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["role"] == "user"
    assert "format" not in payload  # json_mode=False should not set format


def test_ollama_json_generation_with_schema(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify structured JSON generation with schema format parameter."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    expected_dict = {"status": "ACTIVE", "code": 200}
    mock_response.json.return_value = {
        "model": "qwen3:4b-instruct-2507-q4_K_M",
        "message": {"role": "assistant", "content": json.dumps(expected_dict)},
        "done": True,
    }
    mock_httpx_post.return_value = mock_response

    schema = {
        "type": "object",
        "properties": {"status": {"type": "string"}, "code": {"type": "integer"}},
        "required": ["status", "code"],
    }
    client = OllamaClient(cache_dir=tmp_path / "cache")
    result = client.generate(
        prompt="Output status object",
        json_mode=True,
        response_schema=schema,
    )

    assert result == expected_dict
    payload = mock_httpx_post.call_args.kwargs.get("json", {})
    assert payload["format"] == schema


def test_ollama_json_generation_default_format_json(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify format='json' is passed when json_mode=True but no schema is provided."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "model": "qwen3:4b-instruct-2507-q4_K_M",
        "message": {"role": "assistant", "content": '{"result": "success"}'},
        "done": True,
    }
    mock_httpx_post.return_value = mock_response

    client = OllamaClient(cache_dir=tmp_path / "cache")
    result = client.generate(prompt="Test JSON", json_mode=True)
    assert result == {"result": "success"}

    payload = mock_httpx_post.call_args.kwargs.get("json", {})
    assert payload["format"] == "json"


# ── 4: Malformed JSON Handling ────────────────────────────────────────────────

def test_ollama_malformed_json_raises_parsing_error(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify LLMResponseParsingError is raised when model returns invalid JSON in json_mode."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "model": "qwen3:4b-instruct-2507-q4_K_M",
        "message": {"role": "assistant", "content": "I am not JSON: {invalid"},
        "done": True,
    }
    mock_httpx_post.return_value = mock_response

    client = OllamaClient(cache_dir=tmp_path / "cache")
    with pytest.raises(LLMResponseParsingError, match="could not be parsed as JSON"):
        client.generate(prompt="test", json_mode=True)


# ── 5: Missing Ollama Server (Connection Error) ───────────────────────────────

def test_ollama_connection_error_raises_llm_connection_error(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify LLMConnectionError is raised when Ollama daemon is unreachable."""
    mock_httpx_post.side_effect = httpx.ConnectError("Connection refused")

    client = OllamaClient(cache_dir=tmp_path / "cache", max_retries=1, backoff_base=1.1)
    with pytest.raises(LLMConnectionError, match="Failed to connect to Ollama server"):
        client.generate(prompt="test", json_mode=False)


# ── 6: Missing Model (HTTP 404) ───────────────────────────────────────────────

def test_ollama_missing_model_raises_invalid_model_error(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify LLMInvalidModelError is raised immediately on HTTP 404."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 404
    mock_response.text = '{"error": "model \'nonexistent-model\' not found"}'
    mock_httpx_post.return_value = mock_response

    client = OllamaClient(model="nonexistent-model", cache_dir=tmp_path / "cache", max_retries=1)
    with pytest.raises(LLMInvalidModelError, match="was not found"):
        client.generate(prompt="test", json_mode=False)


# ── 7: Request Timeout ────────────────────────────────────────────────────────

def test_ollama_timeout_raises_llm_timeout_error(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify LLMTimeoutError is raised when request times out after retries."""
    mock_httpx_post.side_effect = httpx.TimeoutException("Read timed out")

    client = OllamaClient(cache_dir=tmp_path / "cache", max_retries=1, backoff_base=1.1)
    with pytest.raises(LLMTimeoutError, match="timed out after 1 retries"):
        client.generate(prompt="test", json_mode=False)


# ── 8: Server Error (HTTP 500) ────────────────────────────────────────────────

def test_ollama_server_error_raises_llm_error_after_retries(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify LLMError is raised after retry exhaustion on 500 status."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 500
    mock_response.text = "Internal Server Error in llama runner"
    mock_httpx_post.return_value = mock_response

    client = OllamaClient(cache_dir=tmp_path / "cache", max_retries=1, backoff_base=1.1)
    with pytest.raises(LLMError, match="Ollama server error"):
        client.generate(prompt="test", json_mode=False)


# ── 9 & 10: Factory & Configuration Tests ────────────────────────────────────

def test_factory_returns_ollama_client(tmp_path: Path) -> None:
    """Verify factory returns OllamaClient when provider='ollama'."""
    client = get_llm_client("ollama", force_new=True, cache_dir=tmp_path / "cache")
    assert isinstance(client, OllamaClient)
    assert client.provider == "ollama"


def test_factory_unsupported_provider_raises_value_error() -> None:
    """Verify factory raises ValueError with informative message on unknown provider."""
    with pytest.raises(ValueError, match="Unsupported LLM provider: 'anthropic'"):
        get_llm_client("anthropic", force_new=True)


def test_configuration_loading_ollama_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Ollama settings and environment variable overrides are loaded correctly."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:custom-model")

    get_settings.cache_clear()
    settings = get_settings()

    assert settings.llm.provider == "ollama"
    assert settings.llm.ollama.base_url == "http://127.0.0.1:11434"
    assert settings.llm.ollama.model == "qwen3:custom-model"

    # Reset cache
    get_settings.cache_clear()


# ── 11: C1 Claim Extractor Compatibility ──────────────────────────────────────

def test_c1_extractor_with_ollama_client(tmp_path: Path) -> None:
    """Verify ClaimExtractor works with OllamaClient output."""
    mock_client = MagicMock(spec=OllamaClient)
    mock_client.provider = "ollama"
    mock_client.generate.return_value = {
        "claims": [
            {
                "claim_text": "PM-KISAN provides Rs 6000 per year.",
                "claim_type": "benefit",
            },
            {
                "claim_text": "Amount is paid in three equal installments.",
                "claim_type": "process",
            },
        ]
    }

    extractor = ClaimExtractor(llm_client=mock_client)
    claims = extractor.extract(
        answer="PM-KISAN provides Rs 6000 per year. Amount is paid in three equal installments."
    )

    assert len(claims) == 2
    assert claims[0].claim_text == "PM-KISAN provides Rs 6000 per year."
    assert claims[1].claim_text == "Amount is paid in three equal installments."
    assert mock_client.generate.called


# ── 12: C2 Claim Classifier Compatibility ─────────────────────────────────────

def test_c2_classifier_with_ollama_client(tmp_path: Path) -> None:
    """Verify ClaimClassifier works with OllamaClient output."""
    mock_client = MagicMock(spec=OllamaClient)
    mock_client.provider = "ollama"
    mock_client.generate.return_value = {
        "classifications": [
            {
                "claim_index": 0,
                "primary_category": "BENEFIT",
                "secondary_categories": [],
                "confidence": 0.95,
                "rationale": "Specifies monetary assistance amount.",
            }
        ]
    }

    classifier = ClaimClassifier(llm_client=mock_client)
    res = classifier.classify_claim("Under PM-KISAN farmers receive 6000 rupees.")

    assert res.primary_category == ClaimCategory.BENEFIT
    assert "assistance" in res.rationale


# ── 13 & 14: C4 Complete Evidence Index Coverage & Missing Index Handling ──────

def _make_sample_evidence(evidence_id: str, text: str) -> EvidenceResult:
    return EvidenceResult(
        evidence_id=evidence_id,
        claim_id="c1",
        chunk_id=f"chk-{evidence_id}",
        evidence_text=text,
        similarity_score=0.9,
        source_id="PMK_GUIDELINES",
        scheme="PM-KISAN",
        doc_title="Guidelines",
        source_url="https://pmkisan.gov.in",
        published_date="2020-03-29",
        effective_date="2020-03-29",
        version_label="2020",
        authority_tier=1,
        start_page=1,
        end_page=1,
        source_file="guidelines.pdf",
    )


def test_c4_matcher_with_ollama_complete_coverage() -> None:
    """Verify ClaimEvidenceMatcher succeeds with complete evidence coverage from Ollama."""
    mock_client = MagicMock(spec=OllamaClient)
    mock_client.provider = "ollama"
    mock_client.generate.return_value = {
        "matches": [
            {
                "evidence_index": 0,
                "relationship": "SUPPORTS",
                "confidence": 0.95,
                "rationale": "Passage directly confirms the 6000 figure.",
                "matched_details": ["6000 figure"],
                "conflicting_details": [],
                "missing_details": [],
            },
            {
                "evidence_index": 1,
                "relationship": "NOT_RELEVANT",
                "confidence": 0.85,
                "rationale": "Passage discusses unrelated administrative rules.",
                "matched_details": [],
                "conflicting_details": [],
                "missing_details": [],
            },
        ]
    }

    matcher = ClaimEvidenceMatcher(llm_client=mock_client)
    evidences = [
        _make_sample_evidence("ev1", "Scheme provides 6000 per year."),
        _make_sample_evidence("ev2", "Guidelines published in 2020."),
    ]

    matches = matcher.match(claim="PM-KISAN provides 6000 per year.", evidence=evidences)
    assert len(matches) == 2
    assert matches[0].relationship == MatchRelationship.SUPPORTS
    assert matches[1].relationship == MatchRelationship.NOT_RELEVANT


def test_c4_matcher_missing_index_triggers_repair_and_succeeds() -> None:
    """Verify ClaimEvidenceMatcher detects missing indices and repairs with targeted retry."""
    mock_client = MagicMock(spec=OllamaClient)
    mock_client.provider = "ollama"

    # Call 1: Returns only index 0 (missing index 1)
    call1_resp = {
        "matches": [
            {
                "evidence_index": 0,
                "relationship": "SUPPORTS",
                "confidence": 0.95,
                "rationale": "Passage confirms claim.",
                "matched_details": ["confirms"],
                "conflicting_details": [],
                "missing_details": [],
            }
        ]
    }
    # Call 2 (repair retry): Returns both indices 0 and 1
    call2_resp = {
        "matches": [
            {
                "evidence_index": 0,
                "relationship": "SUPPORTS",
                "confidence": 0.95,
                "rationale": "Passage confirms claim.",
                "matched_details": ["confirms"],
                "conflicting_details": [],
                "missing_details": [],
            },
            {
                "evidence_index": 1,
                "relationship": "NOT_RELEVANT",
                "confidence": 0.90,
                "rationale": "Not relevant.",
                "matched_details": [],
                "conflicting_details": [],
                "missing_details": [],
            },
        ]
    }
    mock_client.generate.side_effect = [call1_resp, call2_resp]

    matcher = ClaimEvidenceMatcher(llm_client=mock_client)
    evidences = [
        _make_sample_evidence("ev1", "Scheme provides 6000 per year."),
        _make_sample_evidence("ev2", "Other content."),
    ]

    matches = matcher.match(claim="PM-KISAN provides 6000.", evidence=evidences)
    assert len(matches) == 2
    assert mock_client.generate.call_count == 2  # Proves targeted repair attempt was made


# ── 15: EvaluationRunner Fingerprint Capture ──────────────────────────────────

def test_evaluation_runner_fingerprint_with_ollama(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify EvaluationRunner captures Ollama configuration in its fingerprint."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")

    get_settings.cache_clear()
    runner = EvaluationRunner()
    fp = runner.get_configuration_fingerprint()

    assert fp["llm_provider"] == "ollama"
    assert fp["llm_model"] == "qwen3:4b-instruct-2507-q4_K_M"
    assert "fingerprint_hash" in fp
    get_settings.cache_clear()


# ── 16: Live Integration Test (Guarded) ───────────────────────────────────────

@pytest.mark.skipif(not _is_ollama_reachable(), reason="Local Ollama daemon is not reachable on localhost:11434")
def test_live_ollama_integration_basic_json() -> None:
    """Live smoke test that runs only if Ollama is actively reachable."""
    client = OllamaClient(timeout=30.0)
    res = client.generate(
        prompt="Respond with a JSON object: {\"status\": \"OK\", \"engine\": \"Verity\"}",
        json_mode=True,
    )
    assert isinstance(res, dict)
    assert "status" in res
