"""
tests/test_database.py
~~~~~~~~~~~~~~~~~~~~~~
Unit and integration test suite for Step 6.1 – Neon PostgreSQL Connection and SQLAlchemy Foundation.

Tests:
  1. Missing DATABASE_URL raises DatabaseNotConfiguredError.
  2. Invalid database schemes raise InvalidDatabaseURLError.
  3. PostgreSQL URL normalization to postgresql+psycopg:// with parameter preservation.
  4. Credential masking (mask_database_url).
  5. Lazy engine creation without immediate network access.
  6. Session factory configuration (autocommit=False, autoflush=False).
  7. get_db() request dependency session cleanup.
  8. get_db() transaction rollback on exception.
  9. check_database_connectivity() with successful SELECT 1.
  10. check_database_connectivity() handling errors gracefully without credential leaks.
  11. Database health endpoint (/api/v1/health/database) 200 OK when connected.
  12. Database health endpoint 503 Service Unavailable when unreachable.
  13. Basic process health (/health, /api/v1/health) independence from database.
  14. Engine disposal and singleton cleanup.
  15. SQLAlchemy 2.x Declarative Base verification.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session

from verity.api.main import create_app
from verity.config import DatabaseConfig, Settings
from verity.db import (
    Base,
    DatabaseConnectionError,
    DatabaseError,
    DatabaseNotConfiguredError,
    InvalidDatabaseURLError,
    check_database_connectivity,
    create_db_engine,
    dispose_engine,
    get_db,
    get_engine,
    get_session_factory,
    mask_database_url,
    normalize_database_url,
)


# ── 1. Configuration & URL Normalization Tests ────────────────────────────────

def test_missing_database_url_raises() -> None:
    with pytest.raises(DatabaseNotConfiguredError, match="DATABASE_URL is not configured"):
        normalize_database_url("")

    with pytest.raises(DatabaseNotConfiguredError):
        normalize_database_url("   ")

    with pytest.raises(DatabaseNotConfiguredError):
        create_db_engine(database_url="")


def test_invalid_database_scheme_raises() -> None:
    with pytest.raises(InvalidDatabaseURLError, match="Unsupported database scheme 'mysql'"):
        normalize_database_url("mysql://root:pass@localhost:3306/db")

    with pytest.raises(InvalidDatabaseURLError, match="Unsupported database scheme 'sqlite'"):
        normalize_database_url("sqlite:///data.db")

    with pytest.raises(InvalidDatabaseURLError, match="Unsupported database scheme 'http'"):
        normalize_database_url("http://example.com")


def test_postgresql_url_normalization() -> None:
    # Standard postgres://
    url1 = "postgres://user:secret@ep-host.neon.tech:5432/neondb?sslmode=require"
    norm1 = normalize_database_url(url1)
    assert norm1.startswith("postgresql+psycopg://")
    assert "sslmode=require" in norm1
    assert "ep-host.neon.tech" in norm1

    # Standard postgresql://
    url2 = "postgresql://myuser:mypass@localhost:5432/verity_ai?channel_binding=require"
    norm2 = normalize_database_url(url2)
    assert norm2.startswith("postgresql+psycopg://")
    assert "channel_binding=require" in norm2

    # Already postgresql+psycopg://
    url3 = "postgresql+psycopg://user:pass@host/db"
    norm3 = normalize_database_url(url3)
    assert norm3 == url3


def test_mask_database_url_redacts_credentials() -> None:
    raw_url = "postgresql+psycopg://postgres_user:VerySecretPassword123@ep-sample-12345.us-east-2.aws.neon.tech:5432/neondb?sslmode=require"
    masked = mask_database_url(raw_url)

    assert "VerySecretPassword123" not in masked
    assert "postgres_user:***@" in masked
    assert "ep-sample-12345.us-east-2.aws.neon.tech:5432/neondb?sslmode=require" in masked

    # URL without password
    no_pass_url = "postgresql://host:5432/db"
    assert mask_database_url(no_pass_url) == "postgresql://host:5432/db"

    # Empty
    assert mask_database_url("") == "[NOT_CONFIGURED]"


# ── 2. Engine & Session Management Tests ──────────────────────────────────────

def test_create_engine_lazy_no_immediate_network_access() -> None:
    # Engine creation does not establish a connection until connect() or execute() is called
    test_url = "postgresql://user:pass@dummy-host-that-does-not-exist.neon.tech:5432/db?sslmode=require"
    engine = create_db_engine(database_url=test_url, pool_timeout=5.0)
    assert engine is not None
    assert str(engine.url).startswith("postgresql+psycopg://")
    engine.dispose()


def test_session_factory_creation() -> None:
    test_url = "postgresql://user:pass@dummy-host.neon.tech:5432/db"
    engine = create_db_engine(database_url=test_url)
    factory = get_session_factory(engine)
    assert factory is not None

    session = factory()
    assert isinstance(session, Session)
    assert session.autoflush is False
    assert session.expire_on_commit is False
    session.close()
    engine.dispose()


def test_get_db_dependency_lifecycle() -> None:
    mock_session = MagicMock(spec=Session)
    mock_factory = MagicMock(return_value=mock_session)

    with patch("verity.db.session.get_session_factory", return_value=mock_factory):
        db_gen = get_db()
        yielded_session = next(db_gen)

        assert yielded_session is mock_session
        assert mock_session.close.call_count == 0

        # Complete generator cleanly
        with pytest.raises(StopIteration):
            next(db_gen)

        # Closed in finally block
        assert mock_session.close.call_count == 1
        assert mock_session.rollback.call_count == 0


def test_get_db_dependency_rollback_on_exception() -> None:
    mock_session = MagicMock(spec=Session)
    mock_factory = MagicMock(return_value=mock_session)

    with patch("verity.db.session.get_session_factory", return_value=mock_factory):
        db_gen = get_db()
        yielded_session = next(db_gen)
        assert yielded_session is mock_session

        # Simulate exception inside route handler
        with pytest.raises(RuntimeError, match="Database query error in route"):
            db_gen.throw(RuntimeError("Database query error in route"))

        # Rolled back and closed
        assert mock_session.rollback.call_count == 1
        assert mock_session.close.call_count == 1


def test_dispose_engine_cleans_singletons() -> None:
    test_url = "postgresql://user:pass@dummy.neon.tech/db"
    with patch("verity.db.session.get_settings") as mock_settings:
        mock_settings.return_value.database_url = test_url
        mock_settings.return_value.database = DatabaseConfig()

        eng1 = get_engine()
        assert eng1 is not None

        dispose_engine()
        import verity.db.session as dbs
        assert dbs._ENGINE is None
        assert dbs._SESSION_FACTORY is None


# ── 3. Connectivity Verification Tests ────────────────────────────────────────

def test_check_database_connectivity_success() -> None:
    mock_engine = MagicMock()
    mock_conn = MagicMock()
    mock_result = MagicMock()
    mock_result.scalar.return_value = 1
    mock_conn.execute.return_value = mock_result
    mock_engine.connect.return_value.__enter__.return_value = mock_conn

    assert check_database_connectivity(engine=mock_engine) is True
    mock_conn.execute.assert_called_once()


def test_check_database_connectivity_failure_returns_false() -> None:
    mock_engine = MagicMock()
    mock_engine.connect.side_effect = OperationalError("Connection refused", None, None)

    # Must return False rather than bubbling exception or leaking raw trace
    assert check_database_connectivity(engine=mock_engine) is False


def test_check_database_connectivity_unconfigured_returns_false() -> None:
    with patch("verity.db.session.get_engine", side_effect=DatabaseNotConfiguredError("No DB URL")):
        assert check_database_connectivity(engine=None) is False


# ── 4. FastAPI Health Route Integration Tests ────────────────────────────────

def test_database_health_endpoint_healthy() -> None:
    app = create_app()
    with patch("verity.api.routes.health.check_database_connectivity", return_value=True):
        client = TestClient(app)
        resp = client.get("/api/v1/health/database")

        assert resp.status_code == 200
        data = resp.json()
        assert data["database"] == "connected"
        assert data["status"] == "healthy"
        # No credentials or connection strings leaked
        assert "password" not in resp.text.lower()
        assert "postgresql" not in resp.text.lower()


def test_database_health_endpoint_unhealthy() -> None:
    app = create_app()
    with patch("verity.api.routes.health.check_database_connectivity", return_value=False):
        client = TestClient(app)
        resp = client.get("/api/v1/health/database")

        assert resp.status_code == 503
        data = resp.json()
        assert data["database"] == "unavailable"
        assert data["status"] == "unhealthy"


def test_basic_health_endpoints_remain_unaffected() -> None:
    app = create_app()
    client = TestClient(app)

    # Even if database is down or unconfigured, standard liveness endpoints remain 200 OK
    with patch("verity.db.session.check_database_connectivity", return_value=False):
        resp_root = client.get("/health")
        assert resp_root.status_code == 200
        assert resp_root.json()["status"] == "ok"

        resp_v1 = client.get("/api/v1/health")
        assert resp_v1.status_code == 200
        assert resp_v1.json()["status"] == "ok"


# ── 5. Declarative Base Test ──────────────────────────────────────────────────

def test_declarative_base_class() -> None:
    assert issubclass(Base, DeclarativeBase)

    # Subclassing works for future models
    class DummyEntity(Base):
        __tablename__ = "test_entities"
        from sqlalchemy import Column, Integer
        id = Column(Integer, primary_key=True)

    assert DummyEntity.__tablename__ == "test_entities"
