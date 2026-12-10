"""Create the RetailPulse tables in PostgreSQL from database/schema.sql.

Run from the repository root:
    python -m pipeline.create_schema            # create everything (safe to re-run)
    python -m pipeline.create_schema --reset    # DELETE all RetailPulse tables and data, then recreate

How it works:
  1. Read database/schema.sql and list the tables and views it should create.
  2. Ask PostgreSQL which of those already exist.
  3. None exist      -> run the whole file inside ONE transaction.
     All exist       -> nothing to do.
     Only some exist -> stop and explain (something went wrong earlier).
  4. Check again that all 36 tables and 3 views are now there.

The single transaction matters: if any statement fails, PostgreSQL undoes
everything from this run, so you never end up with half a database.
(MySQL cannot do this: each CREATE TABLE there commits on its own.)
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.engine import Connection

from pipeline.config import REPO_ROOT

log = logging.getLogger("create_schema")

SCHEMA_FILE = REPO_ROOT / "database" / "schema.sql"
SCHEMAS = ["core", "ml", "ops", "app", "reporting"]

_TABLE_RE = re.compile(r"^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(\w+\.\w+)", re.IGNORECASE | re.MULTILINE)
_VIEW_RE = re.compile(r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?VIEW\s+(\w+\.\w+)", re.IGNORECASE | re.MULTILINE)


def read_schema(path: Path = SCHEMA_FILE) -> str:
    return Path(path).read_text(encoding="utf-8")


def expected_objects(sql: str) -> tuple[set[str], set[str]]:
    """Table and view names ("schema.name") that the SQL file creates.

    Lines starting with -- are comments, so they are ignored."""
    code = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    return set(_TABLE_RE.findall(code)), set(_VIEW_RE.findall(code))


def decide(expected: set[str], existing: set[str]) -> str:
    """What to do, given what should exist and what already exists.

    Returns "create", "already_done" or "partial"."""
    found = expected & existing
    if not found:
        return "create"
    if found == expected:
        return "already_done"
    return "partial"


def existing_objects(conn: Connection) -> tuple[set[str], set[str]]:
    """Tables and views that exist now in the RetailPulse schemas."""
    rows = conn.execute(text(
        "SELECT table_schema || '.' || table_name, table_type "
        "FROM information_schema.tables WHERE table_schema = ANY(:schemas)"), {"schemas": SCHEMAS}).all()
    tables = {name for name, kind in rows if kind == "BASE TABLE"}
    views = {name for name, kind in rows if kind == "VIEW"}
    return tables, views


def drop_all(conn: Connection) -> None:
    """Delete the five RetailPulse schemas and everything inside them."""
    for schema in reversed(SCHEMAS):
        conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create the RetailPulse tables in PostgreSQL.")
    parser.add_argument("--reset", action="store_true",
                        help="delete ALL RetailPulse tables and their data first, then recreate them")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from pipeline.db import get_engine  # imported here so the tests do not need a database

    sql = read_schema()
    want_tables, want_views = expected_objects(sql)
    log.info("schema.sql defines %d tables and %d views", len(want_tables), len(want_views))

    try:
        engine = get_engine()
        with engine.begin() as conn:
            if args.reset:
                answer = input("This deletes ALL RetailPulse tables and data. Type YES to continue: ")
                if answer.strip() != "YES":
                    log.info("Cancelled. Nothing was changed.")
                    return 1
                drop_all(conn)
                log.info("Dropped schemas: %s", ", ".join(SCHEMAS))

            have_tables, have_views = existing_objects(conn)
            action = decide(want_tables | want_views, have_tables | have_views)

            if action == "already_done":
                log.info("All %d tables and %d views already exist. Nothing to do.",
                         len(want_tables), len(want_views))
                return 0
            if action == "partial":
                found = len((want_tables | want_views) & (have_tables | have_views))
                log.error("Only %d of %d objects exist: the database is half-built.",
                          found, len(want_tables | want_views))
                log.error("Run again with --reset to start clean.")
                return 1

            # Run the whole file in this one transaction (engine.begin() commits at the end).
            conn.exec_driver_sql(sql)
            have_tables, have_views = existing_objects(conn)
    except RuntimeError as exc:  # missing .env settings
        log.error("%s", exc)
        return 1
    except Exception as exc:
        log.error("Failed, nothing was created: %s", str(exc).splitlines()[0])
        return 1

    missing = (want_tables - have_tables) | (want_views - have_views)
    if missing:
        log.error("Still missing after creation: %s", ", ".join(sorted(missing)))
        return 1
    for schema in SCHEMAS:
        n_t = sum(name.startswith(schema + ".") for name in have_tables)
        n_v = sum(name.startswith(schema + ".") for name in have_views)
        log.info("  %-10s %2d tables  %d views", schema, n_t, n_v)
    log.info("Created %d tables and %d views.", len(have_tables), len(have_views))
    return 0


if __name__ == "__main__":
    sys.exit(main())
