"""
tests/test_groq_llm.py
~~~~~~~~~~~~~~~~~~~~~~
Unit tests for Step 9.2.2 Groq LLM provider integration:
- BaseLLMClient interface compliance.
- GroqClient initialization, configuration, and caching.
- Schema strictification (to_strict_json_schema).
- Structured JSON and schema response format handling.
- Mocked error handling (401 auth, 404 invalid model, 429 rate limit, 429 quota exhaustion, timeout).
- Provider factory dispatch and switching.
- Integration with C1 Extractor, C2 Classifier, C4 Matcher.
- Credential redaction in repr and logs.
- EvaluationRunner fingerprinting.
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
from verity.evaluation.eval_runner import EvaluationRunner
from verity.llm.base import (
    BaseLLMClient,
    LLMAuthenticationError,
    LLMError,
    LLMInvalidModelError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMResponseParsingError,
    LLMTimeoutError,
)
from verity.llm.factory import get_llm_client
from verity.llm.gemini_client import GeminiClient
from verity.llm.groq_client import GroqClient, to_strict_json_schema
from verity.retrieval.retriever import EvidenceResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_httpx_post(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Mock httpx.Client.post to prevent live network calls."""
    mock_post = MagicMock()
    monkeypatch.setattr(httpx.Client, "post", mock_post)
    return mock_post


# ── Initialization & Interface Tests ──────────────────────────────────────────

def test_groq_client_inherits_base_interface(tmp_path: Path) -> None:
    """Verify GroqClient implements BaseLLMClient."""
    client = GroqClient(
        api_key="gsk_test1234567890abcdef1234567890",
        model="openai/gpt-oss-20b",
        cache_dir=tmp_path / "cache",
    )
    assert isinstance(client, BaseLLMClient)
    assert client.provider == "groq"
    assert client.model_name == "openai/gpt-oss-20b"


def test_gemini_client_inherits_base_interface(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify GeminiClient implements BaseLLMClient and retains backward compatibility."""
    monkeypatch.setenv("GEMINI_API_KEY", "mock-gemini-key")
    with patch("google.genai.Client"):
        client = GeminiClient(cache_dir=tmp_path / "gemini_cache")
        assert isinstance(client, BaseLLMClient)
        assert client.provider == "gemini"
        assert client.model_name.startswith("gemini-")


def test_groq_client_missing_api_key_raises_env_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GroqClient raises EnvironmentError if no API key is provided or found."""
    with pytest.raises(EnvironmentError, match="GROQ_API_KEY is not set"):
        GroqClient(api_key="")


def test_credential_redaction_in_repr(tmp_path: Path) -> None:
    """Verify raw API key and fragments are never exposed in GroqClient __repr__."""
    secret_key = "gsk_SUPER_SECRET_KEY_1234567890"
    client = GroqClient(api_key=secret_key, cache_dir=tmp_path / "cache")
    repr_str = repr(client)
    assert secret_key not in repr_str
    assert "[REDACTED]" in repr_str
    assert "gsk_" not in repr_str
    assert "1234567890" not in repr_str


# ── Schema Transformation Tests ───────────────────────────────────────────────

def test_to_strict_json_schema() -> None:
    """Verify recursive conversion to OpenAI/Groq strict JSON Schema constraints."""
    loose_schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "detail": {"type": "string"},
                    },
                    "required": ["id"],
                },
            },
        },
        "required": ["title"],
    }

    strict = to_strict_json_schema(loose_schema)
    assert strict["additionalProperties"] is False
    assert set(strict["required"]) == {"title", "items"}
    inner_items = strict["properties"]["items"]["items"]
    assert inner_items["additionalProperties"] is False
    assert set(inner_items["required"]) == {"id", "detail"}


# ── Structured Output & Completion Tests ──────────────────────────────────────

def test_groq_client_generate_structured_json(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify successful structured JSON completion with response_format payload."""
    fake_payload = {"claims": [{"claim_text": "Sample claim."}]}
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [{"message": {"content": json.dumps(fake_payload)}}]
    }
    mock_httpx_post.return_value = mock_response

    client = GroqClient(
        api_key="gsk_mock_key_12345",
        model="openai/gpt-oss-20b",
        cache_dir=tmp_path / "cache",
    )

    schema = {
        "type": "object",
        "properties": {"claims": {"type": "array", "items": {"type": "string"}}},
        "required": ["claims"],
    }
    res = client.generate(
        prompt="Extract claims",
        json_mode=True,
        response_schema=schema,
        system_instruction="System instruction",
    )

    assert isinstance(res, dict)
    assert res == fake_payload

    # Inspect call args
    call_kwargs = mock_httpx_post.call_args.kwargs
    assert call_kwargs["json"]["model"] == "openai/gpt-oss-20b"
    assert call_kwargs["json"]["response_format"]["type"] == "json_schema"
    assert call_kwargs["json"]["response_format"]["json_schema"]["strict"] is True
    assert call_kwargs["headers"]["Authorization"] == "Bearer gsk_mock_key_12345"


def test_groq_client_malformed_json_raises_parsing_error(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify invalid JSON in json_mode raises LLMResponseParsingError."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Not a valid JSON {"}}]
    }
    mock_httpx_post.return_value = mock_response

    client = GroqClient(api_key="gsk_mock_key_12345", cache_dir=tmp_path / "cache")
    with pytest.raises(LLMResponseParsingError, match="could not be parsed as JSON"):
        client.generate("Test prompt", json_mode=True)


# ── Error Handling Tests ──────────────────────────────────────────────────────

def test_groq_client_auth_error_aborts_immediately(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify 401/403 raises LLMAuthenticationError without retrying."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 401
    mock_response.text = '{"error": {"message": "Invalid API Key"}}'
    mock_httpx_post.return_value = mock_response

    client = GroqClient(api_key="gsk_bad_key", max_retries=3, cache_dir=tmp_path / "cache")
    with pytest.raises(LLMAuthenticationError, match="check GROQ_API_KEY"):
        client.generate("Test prompt")

    # Exactly 1 call; must NOT retry authentication errors
    assert mock_httpx_post.call_count == 1


def test_groq_client_invalid_model_error_aborts_immediately(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify 404 model not found raises LLMInvalidModelError without retrying."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 404
    mock_response.text = '{"error": {"message": "Model not found"}}'
    mock_httpx_post.return_value = mock_response

    client = GroqClient(api_key="gsk_mock", model="invalid/model-id", max_retries=3, cache_dir=tmp_path / "cache")
    with pytest.raises(LLMInvalidModelError, match="invalid/model-id"):
        client.generate("Test prompt")

    assert mock_httpx_post.call_count == 1


def test_groq_client_daily_quota_exhaustion_halts_immediately(mock_httpx_post: MagicMock, tmp_path: Path) -> None:
    """Verify daily or token quota exhaustion raises LLMQuotaExhaustedError without retrying."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 429
    mock_response.text = '{"error": {"message": "Quota exceeded for quota metric: tokens per day (TPD)"}}'
    mock_httpx_post.return_value = mock_response

    client = GroqClient(api_key="gsk_mock", max_retries=3, cache_dir=tmp_path / "cache")
    with pytest.raises(LLMQuotaExhaustedError, match="Groq quota exhausted"):
        client.generate("Test prompt")

    # Exactly 1 call; must NOT retry quota errors
    assert mock_httpx_post.call_count == 1


def test_groq_client_transient_rate_limit_retries_and_raises_rate_limit_error(
    mock_httpx_post: MagicMock,
    tmp_path: Path,
) -> None:
    """Verify transient 429 rate limit retries with backoff and raises LLMRateLimitError when exhausted."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 429
    mock_response.text = '{"error": {"message": "Rate limit reached for requests per minute (RPM)"}}'
    mock_response.headers = {"retry-after": "0.01"}
    mock_httpx_post.return_value = mock_response

    client = GroqClient(api_key="gsk_mock", max_retries=2, backoff_base=0.01, cache_dir=tmp_path / "cache")
    with pytest.raises(LLMRateLimitError, match="Groq rate limit exceeded after 2 retries"):
        client.generate("Test prompt")

    # 1 initial + 2 retries = 3 calls
    assert mock_httpx_post.call_count == 3


def test_groq_client_timeout_retries_and_raises_timeout_error(
    mock_httpx_post: MagicMock,
    tmp_path: Path,
) -> None:
    """Verify request timeout retries and raises LLMTimeoutError."""
    mock_httpx_post.side_effect = httpx.TimeoutException("Read timed out")

    client = GroqClient(api_key="gsk_mock", max_retries=2, backoff_base=0.01, cache_dir=tmp_path / "cache")
    with pytest.raises(LLMTimeoutError, match="Groq API call timed out after 2 retries"):
        client.generate("Test prompt")

    assert mock_httpx_post.call_count == 3


# ── Provider Factory & Switching Tests ────────────────────────────────────────

def test_factory_returns_configured_provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify get_llm_client dispatches to Groq or Gemini based on provider argument or configuration."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_factory_test")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini_factory_test")

    with patch("google.genai.Client"):
        groq_client = get_llm_client("groq", force_new=True, cache_dir=tmp_path / "c1")
        assert isinstance(groq_client, GroqClient)
        assert groq_client.provider == "groq"

        gemini_client = get_llm_client("gemini", force_new=True, cache_dir=tmp_path / "c2")
        assert isinstance(gemini_client, GeminiClient)
        assert gemini_client.provider == "gemini"


def test_factory_invalid_provider_raises_value_error() -> None:
    """Verify requesting an unsupported provider raises ValueError."""
    with pytest.raises(ValueError, match="Unsupported LLM provider: 'anthropic'"):
        get_llm_client("anthropic", force_new=True)


# ── Integration with C1, C2, C4 Components ────────────────────────────────────

def test_claim_extractor_uses_groq_client(tmp_path: Path) -> None:
    """Verify C1 ClaimExtractor functions with an injected GroqClient."""
    mock_client = MagicMock(spec=GroqClient)
    mock_client.generate.return_value = {
        "claims": [{"claim_text": "Farmers receive Rs. 6000 under PM-KISAN."}]
    }

    extractor = ClaimExtractor(llm_client=mock_client)
    claims = extractor.extract("PM-KISAN provides Rs. 6000 per year to farmers.")
    assert len(claims) == 1
    assert "Rs. 6000" in claims[0].claim_text
    mock_client.generate.assert_called_once()


def test_claim_classifier_uses_groq_client(tmp_path: Path) -> None:
    """Verify C2 ClaimClassifier functions with an injected GroqClient."""
    mock_client = MagicMock(spec=GroqClient)
    mock_client.generate.return_value = {
        "classifications": [
            {
                "claim_index": 0,
                "primary_category": "FINANCIAL",
                "secondary_categories": ["BENEFIT"],
                "confidence": 0.95,
                "rationale": "Specifies monetary payment.",
            }
        ]
    }

    classifier = ClaimClassifier(llm_client=mock_client)
    res = classifier.classify_claim("Under PM-KISAN, farmers receive Rs. 6000 annually.")
    assert res.primary_category == ClaimCategory.FINANCIAL
    assert res.confidence == 0.95
    mock_client.generate.assert_called_once()


def test_claim_evidence_matcher_uses_groq_client(tmp_path: Path) -> None:
    """Verify C4 ClaimEvidenceMatcher functions with an injected GroqClient."""
    mock_client = MagicMock(spec=GroqClient)
    mock_client.generate.return_value = {
        "matches": [
            {
                "evidence_index": 0,
                "relationship": "SUPPORTS",
                "confidence": 0.92,
                "rationale": "Directly corroborates Rs. 6000 amount.",
                "matched_details": ["Rs. 6000 amount"],
                "conflicting_details": [],
                "missing_details": [],
            }
        ]
    }

    matcher = ClaimEvidenceMatcher(llm_client=mock_client)
    ev = EvidenceResult(
        evidence_id="ev1",
        claim_id="c1",
        chunk_id="chk1",
        evidence_text="The financial benefit of Rs 6000/- per year is payable.",
        similarity_score=0.9,
        source_id="PMK_GUIDELINES",
        scheme="PM-KISAN",
        doc_title="PM-KISAN Operational Guidelines",
        source_url="https://pmkisan.gov.in",
        published_date="2020-03-29",
        effective_date="2020-03-29",
        version_label="2020",
        authority_tier=1,
        start_page=2,
        end_page=2,
        source_file="guidelines.pdf",
    )

    matches = matcher.match("PM-KISAN provides Rs. 6000 per year.", ev)
    assert len(matches) == 1
    assert matches[0].relationship == MatchRelationship.SUPPORTS
    assert matches[0].confidence == 0.92
    mock_client.generate.assert_called_once()


# ── EvaluationRunner Metadata & Fingerprint Tests ─────────────────────────────

def test_evaluation_runner_fingerprint_includes_provider_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify evaluation runner fingerprint includes active LLM provider and model."""
    runner = EvaluationRunner()
    fp = runner.get_configuration_fingerprint()
    assert "llm_provider" in fp
    assert "llm_model" in fp
    assert fp["llm_provider"] in ("groq", "gemini")
    assert "fingerprint_hash" in fp
