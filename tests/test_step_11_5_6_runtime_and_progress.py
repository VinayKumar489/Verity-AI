"""
tests/test_step_11_5_6_runtime_and_progress.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 11.5.6 deterministic tests for canonical O0 primary runtime profile,
/api/v1/health/runtime metadata, real-stage progress tracking, and concurrency lock.
"""
from __future__ import annotations

from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from verity.api.main import create_app
from verity.config import get_settings
from verity.services.verification_service import VerificationService


def test_default_settings_match_canonical_o0():
    get_settings.cache_clear()
    s = get_settings()
    assert s.llm.provider == "ollama"
    assert s.llm.ollama.model == "qwen3:4b-instruct-2507-q4_K_M"
    assert s.llm.ollama.timeout == 480.0
    assert s.evidence.top_n_after_rerank == 3
    assert s.evidence.compact_schema is True
    assert s.vector_store.default_top_k == 3
    assert s.decision.enable_ultra_compact_evidence_matching is False
    assert s.decision.enable_deterministic_numeric_fast_path is False
    assert s.decision.enable_ultra_compact_reliability_recovery is False
    assert s.decision.enable_period_aware_numerical_consistency is False


def test_health_runtime_and_progress_endpoints():
    get_settings.cache_clear()
    client = TestClient(create_app())
    r = client.get("/api/v1/health/runtime")
    assert r.status_code == 200
    body = r.json()
    assert body["profile_id"] == "O0"
    assert body["reference_fingerprint"] == "ecc66bcea2705ef7"
    assert body["top_n_evidence"] == 3
    assert body["compact_schema"] is True
    assert body["corpus_chunks"] == 1114

    p = client.get("/api/v1/verify/progress/nonexistent-id")
    assert p.status_code == 200
    assert p.json()["stage"] == "Idle"


def test_progress_callback_emits_real_stages():
    stages: list[tuple[str, int | None, int | None]] = []
    svc = VerificationService(llm_client=MagicMock())
    svc._vector_store = MagicMock(size=10)
    svc._claim_extractor = MagicMock()
    svc._claim_extractor.compute_answer_id.return_value = "ans-1"
    svc._claim_extractor.extract.return_value = []

    resp = svc.verify_answer(
        answer="PM-KISAN provides Rs. 6,000 per year.",
        persist=False,
        progress_callback=lambda st, comp, tot: stages.append((st, comp, tot)),
    )
    assert resp.status == "NO_CLAIMS_EXTRACTED"
    assert any(st == "Claim extraction" for st, _, _ in stages)
