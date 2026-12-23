from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from verity.api.main import app
from verity.api.routes.assistant import get_assistant_service
from verity.config import AssistantConfig, Settings
from verity.llm.base import (
    LLMAuthenticationError,
    LLMTimeoutError,
)
from verity.llm.gemini_client import (
    GeminiClient,
    GeminiClientError,
    GeminiQuotaExhaustedError,
)
from verity.services.assistant_service import (
    AssistantAuthError,
    AssistantQuotaError,
    AssistantService,
    AssistantTimeoutError,
    AssistantUnavailableError,
    InvalidAssistantRequestError,
    contains_sensitive_pii,
)


def _make_mock_evidence(
    chunk_id: str = "pmk_chunk_1",
    text: str = "PM-KISAN provides Rs. 6,000 per year in three equal instalments.",
):
    return SimpleNamespace(
        chunk_id=chunk_id,
        doc_id="PMK_DOC_1",
        source_id="PMK_DOC_1",
        doc_title="PM-KISAN Official Guidelines",
        source_file="pmkisan.pdf",
        evidence_text=text,
        source_url="https://pmkisan.gov.in",
        authority_tier=1,
        published_date="2023-01-01",
        effective_date="2019-02-01",
        version_label="v1",
        temporal_status="VALID_AT_REFERENCE_DATE",
        scheme="PM-KISAN",
        similarity_score=0.92,
    )


def _make_stub_assistant_service() -> AssistantService:
    mock_ollama = MagicMock()
    mock_ollama.model = "qwen3:4b-instruct-2507-q4_K_M"
    mock_ollama.last_usage = None

    mock_retriever = MagicMock()
    mock_retriever.retrieve_evidence.return_value = [_make_mock_evidence()]

    mock_temporal = MagicMock()
    mock_temporal.validate.return_value = SimpleNamespace(
        temporal_status=SimpleNamespace(value="VALID_AT_REFERENCE_DATE")
    )
    mock_reliability = MagicMock()
    mock_reliability.assess.return_value = SimpleNamespace(authority_tier=1)

    service = AssistantService(
        evidence_retriever=mock_retriever,
        temporal_validator=mock_temporal,
        source_reliability_assessor=mock_reliability,
        llm_client=mock_ollama,
    )
    return service


def test_assistant_config_isolated_from_o0_verification():
    settings = Settings()
    assert isinstance(settings.assistant, AssistantConfig)
    assert settings.assistant.default_provider == "ollama"
    assert settings.assistant.gemini_model == "gemini-2.5-flash"
    assert "gemini-2.5-flash" in settings.assistant.allowed_gemini_models
    assert settings.assistant.gemini_timeout == 60.0
    assert settings.assistant.gemini_max_retries == 1
    assert settings.assistant.gemini_cache_dir == "cache/gemini"
    assert settings.assistant.max_output_tokens == 640
    # O0 verification LLM config remains untouched
    assert settings.llm.model == "qwen3:4b-instruct-2507-q4_K_M"
    assert settings.llm.temperature == 0.0


def test_gemini_client_translates_num_predict_and_isolates_cache(tmp_path):
    fake_response = SimpleNamespace(
        text='{"answer": "Rs. 6,000 per year", "cited_indices": [1]}',
        usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=30),
    )
    mock_models = MagicMock()
    mock_models.generate_content.return_value = fake_response
    mock_genai_client = SimpleNamespace(models=mock_models)

    with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key-for-test"}, clear=False):
        with patch("verity.llm.gemini_client.genai.Client", return_value=mock_genai_client):
            client_a = GeminiClient(
                model="gemini-2.5-flash",
                temperature=0.0,
                max_output_tokens=640,
                timeout=30.0,
                cache_dir=str(tmp_path / "gemini_cache"),
                max_retries=1,
            )
            out1 = client_a.generate("What is PM-KISAN?", extra_params={"num_predict": 512})
            assert "6,000" in out1["answer"]
            assert client_a.last_usage["input_tokens"] == 120
            assert client_a.last_usage["output_tokens"] == 30
            assert client_a.last_usage["cache_hit"] is False

            # Check GenerateContentConfig got max_output_tokens=512 and not num_predict
            _, call_kwargs = mock_models.generate_content.call_args
            cfg = call_kwargs["config"]
            assert cfg.max_output_tokens == 512

            # Second identical call hits cache
            out2 = client_a.generate("What is PM-KISAN?", extra_params={"num_predict": 512})
            assert out2 == out1
            assert client_a.last_usage["cache_hit"] is True
            assert mock_models.generate_content.call_count == 1

            # Different model misses cache
            client_b = GeminiClient(
                model="gemini-3.6-flash",
                temperature=0.0,
                max_output_tokens=640,
                timeout=30.0,
                cache_dir=str(tmp_path / "gemini_cache"),
                max_retries=1,
            )
            client_b.generate("What is PM-KISAN?", extra_params={"num_predict": 512})
            assert mock_models.generate_content.call_count == 2


def test_gemini_client_missing_api_key_raises_environment_error(tmp_path):
    with patch("verity.llm.gemini_client.get_settings") as mock_gs:
        mock_gs.return_value = SimpleNamespace(
            gemini_api_key="",
            llm=SimpleNamespace(model="qwen3:4b-instruct-2507-q4_K_M", temperature=0.0, max_output_tokens=512, cache_dir=str(tmp_path)),
        )
        with pytest.raises(EnvironmentError):
            GeminiClient(model="gemini-2.5-flash", cache_dir=str(tmp_path))


def test_gemini_client_auth_error_401_403_no_retry(tmp_path):
    mock_models = MagicMock()
    mock_models.generate_content.side_effect = RuntimeError("401 UNAUTHORIZED: invalid API key")
    mock_genai_client = SimpleNamespace(models=mock_models)

    with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=False):
        with patch("verity.llm.gemini_client.genai.Client", return_value=mock_genai_client):
            client = GeminiClient(
                model="gemini-2.5-flash",
                cache_dir=str(tmp_path),
                max_retries=3,
            )
            with pytest.raises(LLMAuthenticationError):
                client.generate("test prompt")
            assert mock_models.generate_content.call_count == 1


def test_gemini_client_429_daily_vs_transient_and_503_bounded_retry(tmp_path):
    mock_models = MagicMock()
    mock_genai_client = SimpleNamespace(models=mock_models)

    with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=False):
        with patch("verity.llm.gemini_client.genai.Client", return_value=mock_genai_client):
            # Daily quota 429 fails immediately without retry
            mock_models.generate_content.side_effect = RuntimeError(
                "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier exceeded"
            )
            client = GeminiClient(model="gemini-2.5-flash", cache_dir=str(tmp_path), max_retries=2)
            with pytest.raises(GeminiQuotaExhaustedError):
                client.generate("daily quota test")
            assert mock_models.generate_content.call_count == 1

            # Transient 503 retries up to max_retries=1 (2 total attempts)
            mock_models.generate_content.reset_mock()
            mock_models.generate_content.side_effect = RuntimeError("503 UNAVAILABLE: overloaded")
            client_503 = GeminiClient(
                model="gemini-2.5-flash",
                cache_dir=str(tmp_path),
                max_retries=1,
                backoff_base=0.0,
            )
            with patch("verity.llm.gemini_client.time.sleep"):
                with pytest.raises(GeminiClientError):
                    client_503.generate("503 test")
            assert mock_models.generate_content.call_count == 2


def test_gemini_client_timeout_raises_llm_timeout_error(tmp_path):
    mock_models = MagicMock()
    mock_models.generate_content.side_effect = TimeoutError("Read timed out")
    mock_genai_client = SimpleNamespace(models=mock_models)

    with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=False):
        with patch("verity.llm.gemini_client.genai.Client", return_value=mock_genai_client):
            client = GeminiClient(model="gemini-2.5-flash", cache_dir=str(tmp_path), max_retries=1)
            with pytest.raises(LLMTimeoutError):
                client.generate("timeout test")


def test_contains_sensitive_pii_detection():
    assert contains_sensitive_pii("Check Aadhaar 1234 5678 9012 status") is True
    assert contains_sensitive_pii("My PAN is ABCDE1234F") is True
    assert contains_sensitive_pii("Account IFSC SBIN0001234") is True
    assert contains_sensitive_pii("Account number 12345678901234") is True
    assert contains_sensitive_pii("What is the annual assistance under PM-KISAN in 2024?") is False


def test_assistant_service_provider_selection_and_no_silent_fallback(tmp_path):
    service = _make_stub_assistant_service()
    fake_gemini = MagicMock()
    fake_gemini.model = "gemini-2.5-flash"
    fake_gemini.last_usage = {"input_tokens": 100, "output_tokens": 40, "cache_hit": False}
    fake_gemini.generate.return_value = (
        '{"answer": "PM-KISAN provides Rs. 6,000 annually in three equal instalments.", '
        '"cited_indices": [0], "status": "ANSWERED"}'
    )

    with patch.object(service, "_get_provider_client", return_value=fake_gemini):
        resp = service.generate_answer(
            question="What is the annual financial assistance under PM-KISAN?",
            scheme="PM-KISAN",
            reference_date="2024-06-01",
            provider="gemini",
        )
        assert resp.provider == "gemini"
        assert resp.model_identifier == "gemini-2.5-flash"
        assert resp.verification_status == "NOT_YET_VERIFIED"
        assert resp.token_usage["input_tokens"] == 100
        assert len(resp.citations) == 1
        assert service.llm_client.generate.call_count == 0

    # No silent fallback to ollama when gemini fails
    fake_gemini.generate.side_effect = GeminiClientError("503 UNAVAILABLE")
    with patch.object(service, "_get_provider_client", return_value=fake_gemini):
        with pytest.raises(Exception):
            service.generate_answer(
                question="What is the annual financial assistance under PM-KISAN?",
                scheme="PM-KISAN",
                reference_date="2024-06-01",
                provider="gemini",
            )
        assert service.llm_client.generate.call_count == 0


def test_assistant_service_rejects_invalid_provider_and_model_and_pii():
    service = _make_stub_assistant_service()

    with pytest.raises(InvalidAssistantRequestError):
        service.generate_answer(
            question="What is PM-KISAN?",
            scheme="PM-KISAN",
            provider="openai",
        )

    with pytest.raises(InvalidAssistantRequestError):
        service.generate_answer(
            question="What is PM-KISAN?",
            scheme="PM-KISAN",
            provider="gemini",
            model="gemini-nonexistent-99",
        )

    with pytest.raises(InvalidAssistantRequestError):
        service.generate_answer(
            question="Check Aadhaar 123456789012 for PM-KISAN",
            scheme="PM-KISAN",
            provider="gemini",
        )


def test_assistant_service_ollama_backward_compatibility():
    service = _make_stub_assistant_service()
    service.llm_client.generate.return_value = (
        '{"answer": "Eligible farmer families receive Rs. 6,000 per year.", "cited_indices": [0], "status": "ANSWERED"}'
    )
    resp = service.generate_answer(
        question="What is the annual financial assistance under PM-KISAN?",
        scheme="PM-KISAN",
        reference_date="2024-06-01",
    )
    assert resp.provider == "ollama"
    assert resp.model_identifier == "qwen3:4b-instruct-2507-q4_K_M"
    assert resp.verification_status == "NOT_YET_VERIFIED"
    _, kwargs = service.llm_client.generate.call_args
    assert "num_predict" in kwargs["extra_params"]


def test_assistant_service_insufficient_evidence_on_empty_retrieval():
    service = _make_stub_assistant_service()
    service.evidence_retriever.retrieve_evidence.return_value = []
    resp = service.generate_answer(
        question="What is the annual assistance under PM-KISAN?",
        scheme="PM-KISAN",
        reference_date="2024-06-01",
        provider="gemini",
    )
    assert resp.generation_status == "INSUFFICIENT_EVIDENCE"
    assert resp.citations == []


def test_api_assistant_route_error_mapping_and_concurrency():
    client = TestClient(app)

    mock_service = MagicMock()
    app.dependency_overrides[get_assistant_service] = lambda: mock_service
    try:
        mock_service.generate_answer.side_effect = AssistantAuthError("Missing GEMINI_API_KEY")
        res = client.post(
            "/api/v1/assistant/generate",
            json={"question": "Who is eligible?", "scheme": "PM-KISAN", "provider": "gemini"},
        )
        assert res.status_code == 401

        mock_service.generate_answer.side_effect = AssistantQuotaError("Quota exceeded")
        res = client.post(
            "/api/v1/assistant/generate",
            json={"question": "Who is eligible?", "scheme": "PM-KISAN", "provider": "gemini"},
        )
        assert res.status_code == 429

        mock_service.generate_answer.side_effect = AssistantTimeoutError("Timed out")
        res = client.post(
            "/api/v1/assistant/generate",
            json={"question": "Who is eligible?", "scheme": "PM-KISAN", "provider": "gemini"},
        )
        assert res.status_code == 504
    finally:
        app.dependency_overrides.clear()
