"""
verity/db
~~~~~~~~~
Database connectivity and SQLAlchemy 2.x persistence layer for Verity AI.
"""
from __future__ import annotations

from verity.db.base import Base
from verity.db.models import (
    ClaimRecord,
    EvidenceRecord,
    ExternalSearchLog,
    ProvenanceRecord,
    VerificationRun,
    VerificationSignal,
)
from verity.db.repositories import (
    BaseRepository,
    ClaimRepository,
    EvidenceRepository,
    ExternalSearchRepository,
    ProvenanceRepository,
    VerificationRepository,
    VerificationSignalRepository,
)
from verity.db.session import (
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

__all__ = [
    "Base",
    # Models
    "VerificationRun",
    "ClaimRecord",
    "EvidenceRecord",
    "VerificationSignal",
    "ExternalSearchLog",
    "ProvenanceRecord",
    # Repositories
    "BaseRepository",
    "VerificationRepository",
    "ClaimRepository",
    "EvidenceRepository",
    "VerificationSignalRepository",
    "ExternalSearchRepository",
    "ProvenanceRepository",
    # Connection / Session
    "create_db_engine",
    "get_engine",
    "get_session_factory",
    "dispose_engine",
    "check_database_connectivity",
    "get_db",
    "normalize_database_url",
    "mask_database_url",
    "DatabaseError",
    "DatabaseNotConfiguredError",
    "InvalidDatabaseURLError",
    "DatabaseConnectionError",
]
