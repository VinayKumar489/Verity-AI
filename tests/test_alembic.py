"""
tests/test_alembic.py
~~~~~~~~~~~~~~~~~~~~~
Automated unit tests for Alembic database migration framework in Verity AI.

Verifies configuration, metadata discovery, URL resolution and masking,
revision discovery, and offline SQL generation for upgrades and downgrades
without requiring live network calls to Neon during regular test runs.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Generator
from unittest.mock import patch

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

from verity.config import Settings
from verity.db.base import Base
from verity.db.session import mask_database_url, normalize_database_url


@pytest.fixture
def alembic_config() -> Config:
    """Fixture providing loaded Alembic Config object pointing to alembic.ini."""
    ini_path = Path(__file__).resolve().parent.parent / "alembic.ini"
    assert ini_path.exists(), f"alembic.ini not found at {ini_path}"
    cfg = Config(str(ini_path))
    return cfg


def test_alembic_ini_loads_and_does_not_contain_secrets(alembic_config: Config) -> None:
    """Verify alembic.ini is present, loads valid settings, and does not leak credentials."""
    script_loc = alembic_config.get_main_option("script_location")
    assert script_loc is not None
    assert "alembic" in script_loc

    # Crucial security check: sqlalchemy.url in alembic.ini must be blank or placeholder
    raw_url = alembic_config.get_main_option("sqlalchemy.url")
    assert raw_url is None or raw_url.strip() == "" or "user:pass" not in raw_url


def test_alembic_metadata_discovery_contains_all_models() -> None:
    """Verify Base metadata contains all six Verity AI tables and env.py targets it."""
    expected_tables = {
        "verification_runs",
        "claims",
        "evidence_records",
        "verification_signals",
        "external_search_logs",
        "provenance_records",
    }
    registered_tables = set(Base.metadata.tables.keys())
    assert expected_tables.issubset(registered_tables), (
        f"Missing tables in Base.metadata: {expected_tables - registered_tables}"
    )

    # Verify alembic/env.py explicitly targets Base.metadata
    env_py_path = Path(__file__).resolve().parent.parent / "alembic" / "env.py"
    assert env_py_path.exists()
    content = env_py_path.read_text(encoding="utf-8")
    assert "target_metadata = Base.metadata" in content
    assert "from verity.db.base import Base" in content


def test_database_url_resolution_and_normalization() -> None:
    """Verify database URL normalization converts standard schemes to psycopg 3 driver."""
    raw_pg_url = "postgresql://test_user:test_secret@localhost:5432/test_verity_db"
    normalized = normalize_database_url(raw_pg_url)
    assert normalized.startswith("postgresql+psycopg://")
    assert "test_user" in normalized
    assert "test_verity_db" in normalized

    # Verify env.py integrates normalize_database_url
    env_py_path = Path(__file__).resolve().parent.parent / "alembic" / "env.py"
    content = env_py_path.read_text(encoding="utf-8")
    assert "normalize_database_url" in content
    assert "get_settings" in content


def test_mask_database_url_redacts_credentials() -> None:
    """Verify database URL masking prevents secret exposure in migration logs."""
    raw_url = "postgresql+psycopg://neondb_owner:npg_SecretPass123@ep-cool-host.aws.neon.tech/neondb?sslmode=require"
    masked = mask_database_url(raw_url)

    assert "npg_SecretPass123" not in masked
    assert "neondb_owner:***" in masked
    assert "ep-cool-host.aws.neon.tech" in masked


def test_migration_revision_discovery(alembic_config: Config) -> None:
    """Verify initial migration revision is registered and discoverable by Alembic."""
    script_dir = ScriptDirectory.from_config(alembic_config)
    heads = script_dir.get_heads()

    assert len(heads) == 1, f"Expected 1 head revision, got {heads}"
    head_rev = heads[0]

    revision = script_dir.get_revision(head_rev)
    assert revision is not None
    assert revision.down_revision is None  # Initial baseline migration
    assert "create_initial_verification_schema" in revision.doc.lower()


def test_offline_upgrade_sql_generation(alembic_config: Config) -> None:
    """Verify offline upgrade command generates valid PostgreSQL DDL for all 6 tables."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        command.upgrade(alembic_config, "head", sql=True)

    sql = buf.getvalue()
    assert len(sql) > 0, "No SQL emitted during offline upgrade"

    # Verify version tracking table
    assert "CREATE TABLE alembic_version" in sql

    # Verify all 6 tables exist in DDL
    assert "CREATE TABLE verification_runs" in sql
    assert "CREATE TABLE claims" in sql
    assert "CREATE TABLE external_search_logs" in sql
    assert "CREATE TABLE evidence_records" in sql
    assert "CREATE TABLE verification_signals" in sql
    assert "CREATE TABLE provenance_records" in sql

    # Verify native PostgreSQL types
    assert "UUID" in sql
    assert "JSONB" in sql
    assert "TIMESTAMP WITH TIME ZONE" in sql
    assert "DATE" in sql

    # Verify Foreign Keys and Cascade Rules
    assert "FOREIGN KEY(verification_id) REFERENCES verification_runs (id) ON DELETE CASCADE" in sql
    assert "FOREIGN KEY(claim_id) REFERENCES claims (id) ON DELETE CASCADE" in sql
    assert "FOREIGN KEY(evidence_record_id) REFERENCES evidence_records (id) ON DELETE CASCADE" in sql

    # Verify Indexes
    assert "CREATE INDEX ix_verification_runs_status ON verification_runs" in sql
    assert "CREATE INDEX ix_claims_verification_id_index ON claims" in sql
    assert "CREATE INDEX ix_evidence_records_claim_rank ON evidence_records" in sql
    assert "CREATE INDEX ix_verification_signals_claim_signal ON verification_signals" in sql


def test_offline_downgrade_sql_generation(alembic_config: Config) -> None:
    """Verify offline downgrade command generates valid DDL in reverse dependency order."""
    script_dir = ScriptDirectory.from_config(alembic_config)
    head_rev = script_dir.get_heads()[0]

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        command.downgrade(alembic_config, f"{head_rev}:base", sql=True)

    sql = buf.getvalue()
    assert len(sql) > 0, "No SQL emitted during offline downgrade"

    # Verify DROP TABLE statements appear in reverse dependency order
    pos_prov = sql.find("DROP TABLE provenance_records;")
    pos_sig = sql.find("DROP TABLE verification_signals;")
    pos_ev = sql.find("DROP TABLE evidence_records;")
    pos_search = sql.find("DROP TABLE external_search_logs;")
    pos_claims = sql.find("DROP TABLE claims;")
    pos_runs = sql.find("DROP TABLE verification_runs;")

    assert pos_prov != -1
    assert pos_sig != -1
    assert pos_ev != -1
    assert pos_search != -1
    assert pos_claims != -1
    assert pos_runs != -1

    # Dependency ordering assertions: children must be dropped before parents
    assert pos_prov < pos_ev, "provenance_records must be dropped before evidence_records"
    assert pos_ev < pos_claims, "evidence_records must be dropped before claims"
    assert pos_sig < pos_claims, "verification_signals must be dropped before claims"
    assert pos_claims < pos_runs, "claims must be dropped before verification_runs"
    assert pos_search < pos_runs, "external_search_logs must be dropped before verification_runs"


def test_offline_mode_fallback_without_database_url(alembic_config: Config) -> None:
    """Verify offline DDL generation falls back to postgresql dialect without network or configured URL."""
    buf = io.StringIO()
    empty_settings = Settings(database_url="")

    with patch("verity.config.get_settings", return_value=empty_settings):
        with contextlib.redirect_stdout(buf):
            command.upgrade(alembic_config, "head", sql=True)

    sql = buf.getvalue()
    assert "CREATE TABLE verification_runs" in sql
    assert "UUID" in sql


def test_migration_file_ast_and_exports(alembic_config: Config) -> None:
    """Verify revision script file is syntactically valid python with upgrade/downgrade callables."""
    import ast
    script_dir = ScriptDirectory.from_config(alembic_config)
    head_rev = script_dir.get_heads()[0]
    rev_script = script_dir.get_revision(head_rev)
    assert rev_script is not None

    file_path = Path(rev_script.path)
    assert file_path.exists()
    content = file_path.read_text(encoding="utf-8")

    tree = ast.parse(content, filename=str(file_path))
    func_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "upgrade" in func_names
    assert "downgrade" in func_names


def test_alembic_heads_command_runs_cleanly(alembic_config: Config) -> None:
    """Verify command.heads executes cleanly and outputs head revision."""
    captured: list[str] = []
    alembic_config.print_stdout = lambda text, *args: captured.append(text % args if args else text)
    command.heads(alembic_config)
    assert any("43094b3f2cf7" in line for line in captured)
