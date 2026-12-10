"""Tests for pipeline/create_schema.py. These do not need a database."""
from pipeline.create_schema import SCHEMAS, decide, expected_objects, read_schema


def test_schema_file_defines_36_tables_and_3_views():
    tables, views = expected_objects(read_schema())
    assert len(tables) == 36
    assert len(views) == 3
    # every object lives in one of our five schemas
    assert {name.split(".")[0] for name in tables | views} <= set(SCHEMAS)


def test_schema_file_never_drops_anything():
    # schema.sql only creates; deleting is a separate, deliberate --reset step
    code = "\n".join(l for l in read_schema().splitlines() if not l.lstrip().startswith("--"))
    assert "DROP " not in code.upper()


def test_commented_out_lines_are_ignored():
    sql = "CREATE TABLE core.a (x int);\n-- CREATE TABLE core.b (x int);\nCREATE VIEW reporting.v AS SELECT 1;"
    tables, views = expected_objects(sql)
    assert tables == {"core.a"}
    assert views == {"reporting.v"}


def test_decide():
    want = {"core.a", "core.b"}
    assert decide(want, set()) == "create"
    assert decide(want, {"core.a", "core.b", "other.x"}) == "already_done"
    assert decide(want, {"core.a"}) == "partial"
