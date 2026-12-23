"""
tests/test_token_telemetry.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests verifying real LLM token telemetry capture, serialization,
schema validation, backward compatibility, and error handling.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from verity.evaluation.eval_runner_schema import (
    ClaimMappingStatus,
    DecisionCategory,
    EvaluationResultRecord,
    ExecutionStatus,
    SplitType,
)
from verity.llm.groq_client import GroqClient
from verity.llm.ollama_client import OllamaClient


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_ollama_client(tmp_path: Path) -> OllamaClient:
    return OllamaClient(
        model="qwen3:4b-instruct-2507-q4_K_M",
        base_url="http://localhost:11434",
        cache_dir=tmp_path / "cache_ollama",
        max_retries=0,
    )


@pytest.fixture
def mock_groq_client(tmp_path: Path) -> GroqClient:
    return GroqClient(
        api_key="gsk_test_mock_token_key_12345",
        model="openai/gpt-oss-20b",
        cache_dir=tmp_path / "cache_groq",
        max_retries=0,
    )


def make_dummy_record(**kwargs) -> EvaluationResultRecord:
    base = {
        "case_id": "BENCH-TEST-001",
        "split": SplitType.DEV,
        "scheme": "PM-KISAN",
        "input_claim": "Eligible farmers receive Rs 6,000 annually.",
        "predicted_category": DecisionCategory.SUPPORTED,
        "expected_category": DecisionCategory.SUPPORTED,
        "claim_mapping_status": ClaimMappingStatus.EXACT_SINGLE_CLAIM,
        "execution_status": ExecutionStatus.SUCCESS,
        "processing_time_ms": 1200.5,
    }
    base.update(kwargs)
    return EvaluationResultRecord(**base)


# ── Test Cases ────────────────────────────────────────────────────────────────

def test_ollama_token_capture_and_accumulation(mock_ollama_client: OllamaClient):
    """Verify that OllamaClient captures prompt_eval_count and eval_count from /api/chat responses."""
    # Initially before any calls, telemetry should be None
    initial_usage = mock_ollama_client.get_token_usage()
    assert initial_usage["input_tokens"] is None
    assert initial_usage["output_tokens"] is None
    assert initial_usage["total_tokens"] is None

    mock_resp1 = MagicMock()
    mock_resp1.status_code = 200
    mock_resp1.json.return_value = {
        "message": {"content": '{"claim": "test"}'},
        "prompt_eval_count": 142,
        "eval_count": 38,
        "prompt_eval_duration": 1000,
        "eval_duration": 500,
    }

    mock_resp2 = MagicMock()
    mock_resp2.status_code = 200
    mock_resp2.json.return_value = {
        "message": {"content": '{"claim": "test2"}'},
        "prompt_eval_count": 80,
        "eval_count": 22,
        "prompt_eval_duration": 800,
        "eval_duration": 300,
    }

    with patch("httpx.Client.post", side_effect=[mock_resp1, mock_resp2]):
        mock_ollama_client.generate("prompt 1", json_mode=True)
        usage1 = mock_ollama_client.get_token_usage()
        assert usage1["input_tokens"] == 142
        assert usage1["output_tokens"] == 38
        assert usage1["total_tokens"] == 180

        # Second call should accumulate
        mock_ollama_client.generate("prompt 2", json_mode=True)
        usage2 = mock_ollama_client.get_token_usage()
        assert usage2["input_tokens"] == 142 + 80
        assert usage2["output_tokens"] == 38 + 22
        assert usage2["total_tokens"] == 180 + 102

    # Reset clears back to None
    mock_ollama_client.reset_token_usage()
    usage_reset = mock_ollama_client.get_token_usage()
    assert usage_reset["input_tokens"] is None
    assert usage_reset["output_tokens"] is None
    assert usage_reset["total_tokens"] is None


def test_ollama_missing_telemetry_returns_none(mock_ollama_client: OllamaClient):
    """When the provider response omits prompt_eval_count and eval_count, tokens must remain None, not 0."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "message": {"content": '{"verdict": "SUPPORTED"}'},
        # Intentionally missing prompt_eval_count and eval_count
    }

    with patch("httpx.Client.post", return_value=mock_resp):
        mock_ollama_client.generate("test prompt", json_mode=True)
        usage = mock_ollama_client.get_token_usage()
        assert usage["input_tokens"] is None
        assert usage["output_tokens"] is None
        assert usage["total_tokens"] is None


def test_groq_token_capture_and_reset(mock_groq_client: GroqClient):
    """Verify GroqClient captures prompt_tokens and completion_tokens from OpenAI-compatible response."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": '{"status": "ok"}'}}],
        "usage": {
            "prompt_tokens": 115,
            "completion_tokens": 45,
            "total_tokens": 160,
        },
    }

    with patch("httpx.Client.post", return_value=mock_resp):
        mock_groq_client.generate("groq test", json_mode=True)
        usage = mock_groq_client.get_token_usage()
        assert usage["input_tokens"] == 115
        assert usage["output_tokens"] == 45
        assert usage["total_tokens"] == 160

    mock_groq_client.reset_token_usage()
    usage_reset = mock_groq_client.get_token_usage()
    assert usage_reset["input_tokens"] is None
    assert usage_reset["output_tokens"] is None
    assert usage_reset["total_tokens"] is None


def test_evaluation_result_record_schema_validation():
    """Verify EvaluationResultRecord accepts valid integers, zero, and None for token fields, rejecting negative values."""
    # Valid positive integers
    rec = make_dummy_record(input_tokens=150, output_tokens=50, total_tokens=200)
    assert rec.input_tokens == 150
    assert rec.output_tokens == 50
    assert rec.total_tokens == 200

    # Valid zero integers
    rec_zero = make_dummy_record(input_tokens=0, output_tokens=0, total_tokens=0)
    assert rec_zero.input_tokens == 0
    assert rec_zero.output_tokens == 0
    assert rec_zero.total_tokens == 0

    # Valid None values
    rec_none = make_dummy_record(input_tokens=None, output_tokens=None, total_tokens=None)
    assert rec_none.input_tokens is None
    assert rec_none.output_tokens is None
    assert rec_none.total_tokens is None

    # Negative tokens must raise validation error
    with pytest.raises(ValidationError):
        make_dummy_record(input_tokens=-1)

    with pytest.raises(ValidationError):
        make_dummy_record(output_tokens=-10)


def test_jsonl_null_token_serialization():
    """Verify null tokens serialize cleanly to JSON null without breaking schema."""
    rec = make_dummy_record(input_tokens=None, output_tokens=None, total_tokens=None)
    json_str = rec.model_dump_json()
    data = json.loads(json_str)

    assert "input_tokens" in data
    assert data["input_tokens"] is None
    assert "output_tokens" in data
    assert data["output_tokens"] is None
    assert "total_tokens" in data
    assert data["total_tokens"] is None


def test_jsonl_roundtrip_preserves_tokens():
    """Verify JSONL roundtrip preserves exact token integers."""
    rec = make_dummy_record(input_tokens=523, output_tokens=89, total_tokens=612)
    json_str = rec.model_dump_json()

    rec_loaded = EvaluationResultRecord.model_validate_json(json_str)
    assert rec_loaded.input_tokens == 523
    assert rec_loaded.output_tokens == 89
    assert rec_loaded.total_tokens == 612


def test_backward_compatibility_historical_records_without_tokens():
    """Verify that historical JSONL records lacking token fields deserialize seamlessly with None values."""
    # Minimal historical JSONL record without token fields
    historical_json = {
        "case_id": "BENCH-PMK-001",
        "split": "DEV",
        "scheme": "PM-KISAN",
        "input_claim": "PM-KISAN financial benefit Rs 6000 per year.",
        "predicted_category": "SUPPORTED",
        "expected_category": "SUPPORTED",
        "claim_mapping_status": "EXACT_SINGLE_CLAIM",
        "execution_status": "SUCCESS",
        "processing_time_ms": 450.2,
    }

    line_str = json.dumps(historical_json)
    rec = EvaluationResultRecord.model_validate_json(line_str)

    assert rec.case_id == "BENCH-PMK-001"
    assert rec.input_tokens is None
    assert rec.output_tokens is None
    assert rec.total_tokens is None


def test_token_counts_distinct_from_character_counts(mock_ollama_client: OllamaClient):
    """Strictly verify that token counts reflect actual provider telemetry rather than string character length heuristics."""
    prompt_text = "This is a prompt with exactly 46 characters."
    assert len(prompt_text) == 44

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    # Provider reports 11 tokens, which is completely distinct from string length (44)
    mock_resp.json.return_value = {
        "message": {"content": '{"ok": true}'},
        "prompt_eval_count": 11,
        "eval_count": 5,
    }

    with patch("httpx.Client.post", return_value=mock_resp):
        mock_ollama_client.generate(prompt_text, json_mode=True)
        usage = mock_ollama_client.get_token_usage()
        assert usage["input_tokens"] == 11
        assert usage["input_tokens"] != len(prompt_text)
        assert usage["output_tokens"] == 5
        assert usage["total_tokens"] == 16


def test_cache_telemetry_persistence_and_legacy_cache(mock_ollama_client: OllamaClient, tmp_path: Path):
    """Verify cache entries store usage metadata, and legacy cache entries without usage return None."""
    # 1. New cache entry with usage
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "message": {"content": '{"result": "val"}'},
        "prompt_eval_count": 77,
        "eval_count": 23,
    }

    with patch("httpx.Client.post", return_value=mock_resp):
        res1 = mock_ollama_client.generate("test cache prompt", json_mode=True)
        assert res1 == {"result": "val"}
        usage1 = mock_ollama_client.get_token_usage()
        assert usage1["input_tokens"] == 77
        assert usage1["output_tokens"] == 23

    # Reset telemetry
    mock_ollama_client.reset_token_usage()
    assert mock_ollama_client.get_token_usage()["input_tokens"] is None

    # Next call hits cache and restores telemetry
    with patch("httpx.Client.post") as mock_post:
        res2 = mock_ollama_client.generate("test cache prompt", json_mode=True)
        assert res2 == {"result": "val"}
        mock_post.assert_not_called()  # Proves it was a cache hit
        usage2 = mock_ollama_client.get_token_usage()
        assert usage2["input_tokens"] == 77
        assert usage2["output_tokens"] == 23

    # 2. Legacy cache entry without 'usage' field
    legacy_client = OllamaClient(
        model="qwen3:4b-instruct-2507-q4_K_M",
        cache_dir=tmp_path / "legacy_cache",
        max_retries=0,
    )
    cache_key = legacy_client._make_cache_key(
        prompt="legacy prompt",
        json_mode=True,
        response_schema=None,
        system_instruction=None,
        extra_params={},
    )
    legacy_file = (tmp_path / "legacy_cache") / f"{cache_key}.json"
    legacy_file.write_text(json.dumps({"key": cache_key, "result": {"legacy": True}}), encoding="utf-8")

    with patch("httpx.Client.post") as mock_post:
        res_legacy = legacy_client.generate("legacy prompt", json_mode=True)
        assert res_legacy == {"legacy": True}
        mock_post.assert_not_called()
        usage_legacy = legacy_client.get_token_usage()
        assert usage_legacy["input_tokens"] is None
        assert usage_legacy["output_tokens"] is None
        assert usage_legacy["total_tokens"] is None
