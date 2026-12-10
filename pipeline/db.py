"""Connect to the RetailPulse PostgreSQL database.

Run from the repository root to test the connection:
    python -m pipeline.db

Connection settings come from a file called .env in the repository root
(copy .env.example and fill it in). Keeping the password in .env, and .env
out of git, means it never ends up on GitHub.

Other modules use it like this:
    from pipeline.db import get_engine
    engine = get_engine()
"""
from __future__ import annotations

import logging
import os
import sys

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine

from pipeline.config import REPO_ROOT

log = logging.getLogger("db")

REQUIRED = ["POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD"]


def database_url(env: dict[str, str] | None = None) -> URL:
    """Build the connection address from settings. Raises a clear error if any are missing."""
    if env is None:
        load_dotenv(REPO_ROOT / ".env")
        env = dict(os.environ)
    missing = [k for k in REQUIRED if not env.get(k)]
    if missing:
        raise RuntimeError(
            f"Missing database settings: {', '.join(missing)}. "
            "Copy .env.example to .env in the repository root and fill it in.")
    # URL.create handles special characters in the password safely (e.g. @ or #)
    return URL.create("postgresql+psycopg", username=env["POSTGRES_USER"], password=env["POSTGRES_PASSWORD"],
                      host=env["POSTGRES_HOST"], port=int(env["POSTGRES_PORT"]), database=env["POSTGRES_DB"])


def get_engine(env: dict[str, str] | None = None) -> Engine:
    """A SQLAlchemy engine: the object pandas and our code use to talk to PostgreSQL."""
    return create_engine(database_url(env), pool_pre_ping=True)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        engine = get_engine()
        with engine.connect() as conn:
            version = conn.execute(text("SELECT version()")).scalar_one()
            db, user = conn.execute(text("SELECT current_database(), current_user")).one()
    except RuntimeError as exc:
        log.error("%s", exc)
        return 1
    except Exception as exc:  # connection problems: wrong password, server not running, ...
        log.error("Could not connect: %s", str(exc).splitlines()[0])
        log.error("Check that PostgreSQL is running and that the values in .env are right.")
        return 1
    log.info("Connected to %s", version.split(",")[0])
    log.info("Database: %s   User: %s", db, user)
    return 0


if __name__ == "__main__":
    sys.exit(main())
