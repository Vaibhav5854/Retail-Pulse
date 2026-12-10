"""Tests for the database settings. These do NOT need a running database."""
import pytest

from pipeline.db import database_url

GOOD = {"POSTGRES_HOST": "localhost", "POSTGRES_PORT": "5432", "POSTGRES_DB": "retailpulse",
        "POSTGRES_USER": "retailpulse", "POSTGRES_PASSWORD": "p@ss#word"}


def test_url_is_built_and_password_is_escaped():
    url = database_url(GOOD)
    assert url.drivername == "postgresql+psycopg"
    assert url.database == "retailpulse" and url.port == 5432
    rendered = url.render_as_string(hide_password=False)
    assert "p%40ss%23word" in rendered          # @ and # escaped, so the address is not broken


def test_password_is_hidden_when_printed():
    assert "p@ss#word" not in str(database_url(GOOD))


def test_missing_setting_gives_clear_message():
    bad = {k: v for k, v in GOOD.items() if k != "POSTGRES_PASSWORD"}
    with pytest.raises(RuntimeError, match="POSTGRES_PASSWORD"):
        database_url(bad)
