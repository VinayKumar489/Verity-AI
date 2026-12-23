"""
tests/test_api_functional_step_11_3.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 11.3 deterministic functional & regression tests for Verity AI API.
Uses synthetic fixtures and mocks only (zero DEV/TEST claims, zero live LLM calls).
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from verity.api.main import create_app
from verity.api.routes import verification as verification_route
from verity.db.session import DatabaseError, get_db
from verity.services.verification_service import (
    InvalidVerificationRequestError,
    get_verification_service,
)
from tests.test_api_integration_step_11_2 import _synthetic_response


def test_cors_allows_local_and_rejects_untrusted_origin():
    app = create_app()
    client = TestClient(app)

    allowed = client.options(
        "/api/v1/verify",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"

    rejected = client.options(
        "/api/v1/verify",
        headers={"Origin": "https://untrusted.example.com", "Access-Control-Request-Method": "POST"},
    )
    assert rejected.headers.get("access-control-allow-origin") is None


def test_lock_released_after_service_exception():
    app = create_app()
    mock_service = MagicMock()
    mock_service.verify_answer.side_effect = [
        InvalidVerificationRequestError("Synthetic invalid input"),
        _synthetic_response("SUPPORTED"),
    ]
    app.dependency_overrides[get_verification_service] = lambda: mock_service

    client = TestClient(app)
    r1 = client.post("/api/v1/verify", json={"answer": "Synthetic claim causing 400 error."})
    assert r1.status_code == 400
    assert not verification_route._verification_lock.locked()

    r2 = client.post("/api/v1/verify", json={"answer": "Synthetic follow-up claim after error."})
    assert r2.status_code == 200
    assert r2.json()["overall_decision"]["category"] == "SUPPORTED"
    assert not verification_route._verification_lock.locked()


def test_lock_released_after_unexpected_runtime_exception():
    app = create_app()
    mock_service = MagicMock()
    mock_service.verify_answer.side_effect = [
        RuntimeError("Synthetic unexpected crash"),
        _synthetic_response("CONTRADICTED"),
    ]
    app.dependency_overrides[get_verification_service] = lambda: mock_service

    client = TestClient(app)
    r1 = client.post("/api/v1/verify", json={"answer": "Synthetic claim causing 500 error."})
    assert r1.status_code == 500
    assert not verification_route._verification_lock.locked()

    r2 = client.post("/api/v1/verify", json={"answer": "Synthetic recovery claim."})
    assert r2.status_code == 200
    assert r2.json()["overall_decision"]["category"] == "CONTRADICTED"


def test_persistence_disabled_flag_forwarded():
    app = create_app()
    mock_service = MagicMock()
    resp_obj = _synthetic_response("PARTIALLY_SUPPORTED")
    resp_obj.persistence_status = "NOT_REQUESTED"
    resp_obj.verification_id = None
    mock_service.verify_answer.return_value = resp_obj
    app.dependency_overrides[get_verification_service] = lambda: mock_service

    client = TestClient(app)
    r = client.post(
        "/api/v1/verify",
        json={"answer": "Synthetic claim with persistence disabled.", "persist": False},
    )
    assert r.status_code == 200
    assert r.json()["persistence_status"] == "NOT_REQUESTED"
    assert mock_service.verify_answer.call_args.kwargs.get("persist") is False


def test_database_unavailable_isolated_fixture():
    app = create_app()

    def _broken_db():
        raise DatabaseError("Simulated DB offline")

    app.dependency_overrides[get_db] = _broken_db
    client = TestClient(app)

    r = client.get("/api/v1/verifications")
    assert r.status_code in (500, 503)


def test_health_and_history_remain_responsive_while_verify_locked():
    app = create_app()
    client = TestClient(app)

    async def _check():
        await verification_route._verification_lock.acquire()
        try:
            assert client.get("/api/v1/health").status_code == 200
            assert client.get("/api/v1/verifications?limit=1").status_code == 200
        finally:
            verification_route._verification_lock.release()

    asyncio.run(_check())
