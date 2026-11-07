"""
verity/api/main.py
~~~~~~~~~~~~~~~~~~
FastAPI application factory and entry point for Verity AI backend.
Provides lightweight initialization, CORS configuration, structured error handling,
and process health check endpoints.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from verity.api.routes import api_v1_router
from verity.config import Settings, get_settings
from verity.db.session import DatabaseError

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager.
    Keeps startup lightweight without importing or initializing heavy ML models or databases.
    Disposes of database connection pool cleanly on shutdown.
    """
    logger.info("Starting Verity AI API (version=%s)", app.version)
    yield
    logger.info("Shutting down Verity AI API")
    try:
        from verity.db.session import dispose_engine
        dispose_engine()
    except Exception as exc:
        logger.warning("Error disposing database engine during shutdown: %s", exc)


def create_app(settings: Settings | None = None) -> FastAPI:
    """
    Factory creating a configured FastAPI application.
    """
    app_settings = settings or get_settings()

    app = FastAPI(
        title=app_settings.api.title,
        description=app_settings.api.description,
        version=app_settings.api.version,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ── CORS Middleware ────────────────────────────────────────────────────────
    # Configurable origins from APIConfig; credentials disabled if unrestricted.
    allowed_origins = list(app_settings.api.cors_origins)
    allow_credentials = False if "*" in allowed_origins else True

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Error Handlers ─────────────────────────────────────────────────────────

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.warning(
            "Request validation error at %s %s: %s",
            request.method,
            request.url.path,
            exc.errors(),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": jsonable_encoder(exc.errors()),
                "error": "Validation Error",
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.detail,
                "error": exc.detail if isinstance(exc.detail, str) else "HTTP Error",
            },
        )

    @app.exception_handler(DatabaseError)
    async def database_error_handler(
        request: Request, exc: DatabaseError
    ) -> JSONResponse:
        logger.error(
            "Database error at %s %s: %s",
            request.method,
            request.url.path,
            exc,
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": "Database service is unavailable",
                "error": "Service Unavailable",
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        # Full diagnostics are recorded in server logs; stack traces are redacted from the response
        logger.exception(
            "Unhandled server exception at %s %s: %s",
            request.method,
            request.url.path,
            exc,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "Internal server error",
                "error": "Internal Server Error",
            },
        )

    # ── Root Endpoints ─────────────────────────────────────────────────────────

    @app.get(
        "/",
        tags=["Info"],
        summary="Application Information",
        description="Returns basic application metadata, running status, and API documentation paths.",
    )
    async def root_info() -> dict[str, Any]:
        return {
            "name": app_settings.api.title,
            "version": app_settings.api.version,
            "description": app_settings.api.description,
            "docs_url": "/docs",
            "status": "ok",
        }

    @app.get(
        "/health",
        tags=["Health"],
        summary="API Process Health Check",
        description="Unversioned process liveness check indicating that the HTTP server process is running.",
    )
    async def root_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "verity-api",
            "version": app_settings.api.version,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # ── Router Registration ────────────────────────────────────────────────────
    app.include_router(api_v1_router)

    return app


# Default application instance for Uvicorn: uvicorn verity.api.main:app
app = create_app()


def run() -> None:
    """Run the API server with Uvicorn using settings from get_settings()."""
    import uvicorn

    cfg = get_settings().api
    uvicorn.run("verity.api.main:app", host=cfg.host, port=cfg.port, reload=cfg.reload)


if __name__ == "__main__":
    run()

