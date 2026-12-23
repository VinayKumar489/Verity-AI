from __future__ import annotations

import json
from fastapi.testclient import TestClient

from verity.api.main import app
from verity.services.assistant_service import (
    _ASSISTANT_SYSTEM_INSTRUCTION,
    _SUBTOPIC_KEYWORDS,
)


def test_health_runtime_exposes_assistant_runtime_without_secrets():
    client = TestClient(app)
    res = client.get("/api/v1/health/runtime")
    assert res.status_code == 200
    data = res.json()
    assert data["profile_id"] == "O0"
    assert data["reference_fingerprint"] == "ecc66bcea2705ef7"
    ar = data["assistant_runtime"]
    assert ar["default_provider"] == "ollama"
    assert isinstance(ar["gemini_configured"], bool)
    assert ar["gemini_model"] == "gemini-2.5-flash"
    assert "gemini-2.5-flash" in ar["allowed_gemini_models"]
    assert ar["ollama_model"] == "qwen3:4b-instruct-2507-q4_K_M"
    # Ensure no API key secret is ever leaked
    serialized = json.dumps(data)
    assert "AIza" not in serialized


def test_policy_consistency_safeguards_present():
    assert "superseded" in _ASSISTANT_SYSTEM_INSTRUCTION.lower()
    assert "temporary benefit withholding" in _ASSISTANT_SYSTEM_INSTRUCTION.lower()
    assert "4.1" in _SUBTOPIC_KEYWORDS["exclusion_criteria"]
    assert "higher economic status" in _SUBTOPIC_KEYWORDS["exclusion_criteria"]
