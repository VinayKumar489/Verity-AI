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
