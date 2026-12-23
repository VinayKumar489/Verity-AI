"""
verity/api/routes/health.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Health check endpoints for Verity AI.
Reports process availability and downstream database health through isolated checks.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from verity.config import get_settings
from verity.db.session import check_database_connectivity

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    summary="Versioned API Health Check",
    description="Returns process-level liveness status for the v1 API without exposing secrets or downstream states.",
)
async def get_v1_health() -> dict[str, Any]:
    """
    Versioned health endpoint (/api/v1/health).
    Reports that the FastAPI worker process is alive and responding.
    """
    settings = get_settings()
    return {
        "status": "ok",
        "service": "verity-api",
        "api_version": "v1",
        "version": settings.api.version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get(
    "/health/database",
    summary="Database Health Check",
    description="Performs an isolated connectivity check (SELECT 1) against the configured PostgreSQL database.",
)
async def get_database_health() -> JSONResponse:
    """
    Database health endpoint (/api/v1/health/database).
    Returns:
      - 200 OK {"database": "connected", "status": "healthy"} if connected.
      - 503 Service Unavailable {"database": "unavailable", "status": "unhealthy"} if down or unconfigured.
    Never returns passwords, connection strings, hostnames, or driver stack traces.
    """
    is_connected = check_database_connectivity()
    if is_connected:
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "database": "connected",
                "status": "healthy",
            },
        )

    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "database": "unavailable",
            "status": "unhealthy",
        },
    )


@router.get(
    "/health/runtime",
    summary="Active Runtime Profile & Corpus Metadata",
    description="Returns the active Verity AI verification runtime profile, model, corpus, and Ollama reachability.",
)
async def get_runtime_profile() -> dict[str, Any]:
    import urllib.request
    import json as _json

    settings = get_settings()
    ollama_ok = False
    try:
        with urllib.request.urlopen(f"{settings.llm.ollama.base_url.rstrip('/')}/api/tags", timeout=2) as resp:
            if resp.status == 200:
                data = _json.loads(resp.read().decode("utf-8"))
                ollama_ok = any(m.get("name") == settings.llm.ollama.model for m in data.get("models", []))
    except Exception:
        ollama_ok = False

    dec = settings.decision
    is_o0 = (
        settings.llm.provider == "ollama"
        and settings.evidence.top_n_after_rerank == 3
        and settings.evidence.compact_schema
        and not getattr(dec, "enable_ultra_compact_evidence_matching", False)
        and not getattr(dec, "enable_deterministic_numeric_fast_path", False)
        and not getattr(dec, "enable_ultra_compact_reliability_recovery", False)
        and not getattr(dec, "enable_period_aware_numerical_consistency", False)
    )
    return {
        "profile_id": "O0" if is_o0 else "CUSTOM",
        "reference_fingerprint": "ecc66bcea2705ef7" if is_o0 else None,
        "llm_provider": settings.llm.provider,
        "model": settings.llm.ollama.model if settings.llm.provider == "ollama" else settings.llm.model,
        "model_digest": "0edcdef34593",
        "temperature": settings.llm.ollama.temperature if settings.llm.provider == "ollama" else settings.llm.temperature,
        "max_output_tokens": settings.llm.ollama.max_output_tokens if settings.llm.provider == "ollama" else settings.llm.max_output_tokens,
        "timeout_s": settings.llm.ollama.timeout if settings.llm.provider == "ollama" else None,
        "ollama_available": ollama_ok,
        "embedding_model": settings.embedding.model_name,
        "embedding_dimension": settings.embedding.embedding_dim,
        "top_n_evidence": settings.evidence.top_n_after_rerank,
        "compact_schema": settings.evidence.compact_schema,
        "corpus_name": "Frozen C4",
        "corpus_chunks": 1114,
        "worker_mode": "single_worker_sequential_cpu",
        "experimental_flags": {
            "enable_period_aware_numerical_consistency": getattr(dec, "enable_period_aware_numerical_consistency", False),
            "enable_evidence_grounded_numeric_precedence": getattr(dec, "enable_evidence_grounded_numeric_precedence", False),
            "enable_critical_claim_aggregation": getattr(dec, "enable_critical_claim_aggregation", False),
            "enable_ultra_compact_evidence_matching": getattr(dec, "enable_ultra_compact_evidence_matching", False),
            "enable_deterministic_numeric_fast_path": getattr(dec, "enable_deterministic_numeric_fast_path", False),
            "enable_ultra_compact_reliability_recovery": getattr(dec, "enable_ultra_compact_reliability_recovery", False),
        },
        "assistant_runtime": {
            "default_provider": settings.assistant.default_provider,
            "gemini_configured": bool(settings.gemini_api_key),
            "gemini_model": settings.assistant.gemini_model,
            "allowed_gemini_models": list(settings.assistant.allowed_gemini_models),
            "ollama_model": settings.llm.ollama.model,
        },
        "external_search_available": bool(settings.tavily_api_key),
        "external_search_enabled": bool(settings.search.enabled),
        "external_search_assistant_enabled": bool(settings.search.enabled and settings.search.assistant_enabled),
        "external_search_verification_enabled": bool(settings.search.enabled and settings.search.verification_enabled),
        "tavily_configured": bool(settings.tavily_api_key),
        "supported_retrieval_modes": ["LOCAL_C4", "EXTERNAL_OFFICIAL"],
        "external_search_consent_required": bool(settings.search.require_explicit_consent),
        "external_search_max_results": int(settings.search.max_results),
        "external_search_max_documents": int(settings.search.max_external_docs),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
