"""
scripts/check_database.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Live opt-in database connectivity smoke test for Neon PostgreSQL.

Verifies:
1. DATABASE_URL is configured in .env or environment.
2. PostgreSQL URL normalization and connection handling.
3. Successful execution of SELECT 1.
4. Clean engine disposal.

Security guarantee:
Never prints or logs the raw connection string, credentials, or hostnames.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import text

from verity.config import get_settings
from verity.db.session import (
    DatabaseError,
    create_db_engine,
    dispose_engine,
    mask_database_url,
    normalize_database_url,
)


def main() -> int:
    settings = get_settings()
    raw_url = getattr(settings, "database_url", "")

    if not raw_url or not str(raw_url).strip():
        print("Database configuration: NOT DETECTED")
        print("Please configure DATABASE_URL in .env or environment variables.")
        print("Database smoke test: SKIPPED (Unconfigured)")
        return 1

    print("Database configuration: detected")

    try:
        norm_url = normalize_database_url(raw_url)
    except Exception as exc:
        print(f"PostgreSQL connection: failed (URL validation error: {exc})")
        print("Database smoke test: FAILED")
        return 1

    engine = None
    try:
        # Create an engine with short timeout for responsive live test
        engine = create_db_engine(database_url=norm_url, pool_timeout=5.0)
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1"))
            val = result.scalar()
            if val == 1:
                print("PostgreSQL connection: successful")
                print("SELECT 1 result: 1")
                print("Database smoke test: PASSED")
                return 0
            else:
                print(f"PostgreSQL connection: unexpected response ({val})")
                print("Database smoke test: FAILED")
                return 1
    except Exception as exc:
        err_type = type(exc).__name__
        print(f"PostgreSQL connection: failed ({err_type})")
        print("Database smoke test: FAILED")
        return 1
    finally:
        if engine is not None:
            engine.dispose()
        dispose_engine()


if __name__ == "__main__":
    sys.exit(main())
