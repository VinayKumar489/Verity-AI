"""
verity/db/session.py
~~~~~~~~~~~~~~~~~~~~
SQLAlchemy 2.x engine, session management, and connectivity layer for Neon PostgreSQL.

Provides:
- PostgreSQL URL normalization for psycopg 3 (postgresql+psycopg://).
- Lazy engine initialization with conservative pooling appropriate for serverless Neon.
- Session factory and FastAPI get_db dependency.
- Safe SELECT 1 connectivity check without credential leakage.
- Clean engine disposal for application shutdown.
"""
from __future__ import annotations

import logging
from typing import Any, Generator, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from verity.config import Settings, get_settings

logger = logging.getLogger(__name__)

# ── Global Engine & Sessionmaker Singletons (Lazily Initialized) ───────────────
_ENGINE: Optional[Engine] = None
_SESSION_FACTORY: Optional[sessionmaker[Session]] = None


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class DatabaseError(Exception):
    """Base exception for all Verity AI database layer errors."""


class DatabaseNotConfiguredError(DatabaseError):
    """Raised when database operation is requested but DATABASE_URL is not configured."""


class InvalidDatabaseURLError(DatabaseError):
    """Raised when the configured DATABASE_URL is not a valid PostgreSQL URL."""


class DatabaseConnectionError(DatabaseError):
    """Raised when a database connection attempt fails."""


# ── URL Normalization and Credential Masking ───────────────────────────────────

def normalize_database_url(url: str) -> str:
    """
    Normalize a database URL for SQLAlchemy 2.x with psycopg 3.

    Converts:
      - postgres:// -> postgresql+psycopg://
      - postgresql:// -> postgresql+psycopg://
      - postgresql+psycopg:// -> postgresql+psycopg:// (kept as-is)

    Preserves query parameters (sslmode, channel_binding, etc.).
    Raises InvalidDatabaseURLError if scheme is unsupported or missing.
    """
    if not url or not str(url).strip():
        raise DatabaseNotConfiguredError("DATABASE_URL is not configured.")

    clean_url = str(url).strip()
    try:
        parts = urlsplit(clean_url)
    except Exception as exc:
        raise InvalidDatabaseURLError(f"Malformed database URL syntax: {exc}") from exc

    scheme = parts.scheme.lower()

    if scheme in ("postgres", "postgresql"):
        target_scheme = "postgresql+psycopg"
    elif scheme in ("postgresql+psycopg", "postgresql+psycopg_async"):
        target_scheme = scheme
    else:
        raise InvalidDatabaseURLError(
            f"Unsupported database scheme {scheme!r}. Expected a PostgreSQL connection URL (e.g. postgresql://)."
        )

    return urlunsplit((target_scheme, parts.netloc, parts.path, parts.query, parts.fragment))


def mask_database_url(url: str) -> str:
    """
    Redact password from a database URL for safe logging and diagnostics.
    Example: postgresql+psycopg://user:***@host:5432/dbname?sslmode=require
    """
    if not url or not str(url).strip():
        return "[NOT_CONFIGURED]"

    try:
        parts = urlsplit(str(url).strip())
        netloc = parts.netloc
        if "@" in netloc:
            user_pass, host_port = netloc.split("@", 1)
            if ":" in user_pass:
                user, _ = user_pass.split(":", 1)
                safe_user_pass = f"{user}:***"
            else:
                safe_user_pass = "***"
            safe_netloc = f"{safe_user_pass}@{host_port}"
        else:
            safe_netloc = netloc

        return urlunsplit((parts.scheme, safe_netloc, parts.path, parts.query, parts.fragment))
    except Exception:
        return "[REDACTED_URL]"


# ── Engine & Session Factories ────────────────────────────────────────────────

def create_db_engine(
    database_url: Optional[str] = None,
    settings: Optional[Settings] = None,
    **engine_kwargs: Any,
) -> Engine:
    """
    Create a new SQLAlchemy Engine instance with settings optimized for Neon PostgreSQL.

    Parameters
    ----------
    database_url  : Optional explicit database URL string. Defaults to settings.database_url.
    settings      : Optional Settings instance. Defaults to get_settings().
    engine_kwargs : Optional additional arguments forwarded to create_engine.

    Returns
    -------
    Engine : Configured SQLAlchemy engine.
    """
    app_settings = settings or get_settings()
    raw_url = app_settings.database_url if database_url is None else database_url

    if not raw_url or not str(raw_url).strip():
        raise DatabaseNotConfiguredError(
            "DATABASE_URL is not configured. Set DATABASE_URL in your environment or .env file."
        )

    normalized_url = normalize_database_url(raw_url)
    db_cfg = app_settings.database

    # Default conservative pooling options suitable for Neon serverless PostgreSQL
    default_args: dict[str, Any] = {
        "pool_pre_ping": True,
        "pool_size": getattr(db_cfg, "pool_size", 5),
        "max_overflow": getattr(db_cfg, "max_overflow", 10),
        "pool_timeout": getattr(db_cfg, "pool_timeout", 10.0),
        "pool_recycle": getattr(db_cfg, "pool_recycle", 1800),
        "echo": getattr(db_cfg, "echo", False),
    }
    default_args.update(engine_kwargs)

    masked = mask_database_url(normalized_url)
    logger.debug("Creating database engine for %s (pool_size=%d)", masked, default_args["pool_size"])

    try:
        engine = create_engine(normalized_url, **default_args)
        return engine
    except Exception as exc:
        logger.error("Failed to create database engine for %s: %s", masked, exc)
        raise DatabaseError(f"Failed to create database engine: {exc}") from exc


def get_engine() -> Engine:
    """
    Return the singleton SQLAlchemy engine, creating it lazily on first access.
    """
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = create_db_engine()
    return _ENGINE


def get_session_factory(engine: Optional[Engine] = None) -> sessionmaker[Session]:
    """
    Return a sessionmaker bound to the given or singleton engine.
    """
    global _SESSION_FACTORY
    target_engine = engine or get_engine()
    if _SESSION_FACTORY is None or engine is not None:
        factory = sessionmaker(
            bind=target_engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
        if engine is None:
            _SESSION_FACTORY = factory
        return factory
    return _SESSION_FACTORY


def dispose_engine() -> None:
    """
    Safely close all connection pool checkouts and dispose of the singleton engine.
    Called during application shutdown.
    """
    global _ENGINE, _SESSION_FACTORY
    if _ENGINE is not None:
        logger.info("Disposing database connection pool engine.")
        try:
            _ENGINE.dispose()
        except Exception as exc:
            logger.warning("Error while disposing database engine: %s", exc)
        finally:
            _ENGINE = None
            _SESSION_FACTORY = None


# ── Connectivity Verification ─────────────────────────────────────────────────

def check_database_connectivity(
    engine: Optional[Engine] = None,
    timeout_seconds: float = 5.0,
) -> bool:
    """
    Execute a lightweight SELECT 1 query to verify active database connectivity.

    Never leaks credentials, driver traces, or raw error strings to the caller.
    Returns True if database responded successfully, False otherwise.
    """
    try:
        target_engine = engine or get_engine()
        with target_engine.connect() as conn:
            # Set statement execution timeout if supported or execute SELECT 1
            result = conn.execute(text("SELECT 1"))
            scalar = result.scalar()
            return scalar == 1
    except DatabaseNotConfiguredError:
        logger.debug("Database connectivity check failed: DATABASE_URL not configured.")
        return False
    except SQLAlchemyError as sql_exc:
        logger.warning("Database connectivity check failed (SQLAlchemyError): %s", sql_exc.__class__.__name__)
        return False
    except Exception as exc:
        logger.warning("Database connectivity check failed (Exception): %s", exc.__class__.__name__)
        return False


# ── FastAPI Request Dependency ────────────────────────────────────────────────

def get_db() -> Generator[Session, None, None]:
    """
    FastAPI request-scoped database session dependency.

    Lifecycle:
      1. Obtains a session from the session factory.
      2. Yields session to the calling route handler.
      3. Rolls back transaction if an unhandled exception occurred.
      4. Closes session reliably in finally block.

    Note: Does NOT auto-commit. Calling handlers are responsible for committing transactions.
    """
    factory = get_session_factory()
    session: Session = factory()
    try:
        yield session
    except Exception as exc:
        logger.debug("Rolling back database session due to exception: %s", exc)
        session.rollback()
        raise
    finally:
        session.close()
