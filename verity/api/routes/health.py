"""
verity/api/routes/health.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Health check endpoints for Verity AI.
Reports process availability without claiming downstream ML/DB health.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter
from verity.config import get_settings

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

