"""
alembic/env.py
~~~~~~~~~~~~~~
Alembic migration environment for Verity AI.

Connects to the application's SQLAlchemy 2.x declarative Base metadata
and dynamically resolves the database URL from application settings,
normalizing connection strings and masking credentials in logs.
"""
from __future__ import annotations

import logging
from logging.config import fileConfig
from typing import Optional

from alembic import context
from sqlalchemy import create_engine, pool

from verity.db.base import Base
from verity.db.models import (
    ClaimRecord,
    EvidenceRecord,
    ExternalSearchLog,
    ProvenanceRecord,
    VerificationRun,
    VerificationSignal,
)
from verity.db.session import mask_database_url, normalize_database_url

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

logger = logging.getLogger("alembic.env")

# Target metadata holding all registered ORM models
target_metadata = Base.metadata


def get_database_url() -> str:
    """
    Resolve and normalize the database URL for migrations.

    Priority:
    1. Explicit URL passed via alembic.ini or CLI config (config.get_main_option)
    2. Environment / .env via verity.config.get_settings().database_url
    3. Safe dummy fallback for offline DDL compilation if unconfigured
    """
    url: Optional[str] = config.get_main_option("sqlalchemy.url")

    # If not set in alembic.ini (or set to placeholder/empty), fetch from settings
    if not url or not url.strip() or "localhost/dbname" in url:
        try:
            from verity.config import get_settings
            settings = get_settings()
            url = settings.database_url
        except Exception as exc:
            logger.warning("Could not load application settings: %s", exc)
            url = None

    if not url or not str(url).strip():
        if context.is_offline_mode():
            # In offline mode, a dialect-specific placeholder allows valid DDL emission without live DB
            logger.info("No DATABASE_URL configured; using postgresql+psycopg dialect template for offline mode.")
            return "postgresql+psycopg://localhost/dummy_offline_db"
        raise ValueError(
            "DATABASE_URL is not configured. Set DATABASE_URL in environment or .env file before running online migrations."
        )

    return normalize_database_url(url)


def run_migrations_offline() -> None:
    """
    Run migrations in 'offline' mode.

    Configures the context with a URL and not an Engine.
    Emits raw SQL DDL to script output (e.g. alembic upgrade head --sql).
    """
    url = get_database_url()
    masked = mask_database_url(url)
    logger.info("Running offline migrations with target dialect [%s]", masked)

    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """
    Run migrations in 'online' mode.

    Creates an Engine and associates a connection with the context.
    """
    url = get_database_url()
    masked = mask_database_url(url)
    logger.info("Running online migrations against target database [%s]", masked)

    connectable = create_engine(url, poolclass=pool.NullPool)

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
