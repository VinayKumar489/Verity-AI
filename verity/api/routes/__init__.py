"""
verity/api/routes/__init__.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
API route aggregation for Verity AI.
Mounts versioned routers under /api/v1.
"""
from __future__ import annotations

from fastapi import APIRouter
from verity.api.routes.assistant import router as assistant_router
from verity.api.routes.health import router as health_router
from verity.api.routes.history import router as history_router
from verity.api.routes.verification import router as verification_router

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health_router)
api_v1_router.include_router(verification_router)
api_v1_router.include_router(history_router)
api_v1_router.include_router(assistant_router)

__all__ = ["api_v1_router"]
