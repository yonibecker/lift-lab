from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import liftlab
from liftlab.klaviyo import client

APP = str(Path(liftlab.__file__).with_name("dashboard.py"))


@pytest.fixture
def app(monkeypatch):
    def no_key(*_):
        raise client.KlaviyoError("no key")

    monkeypatch.setattr(client, "load_key", no_key)
    return AppTest.from_file(APP, default_timeout=60).run()


def test_simulated_results_work_without_a_klaviyo_key(app):
    assert not app.exception
    assert "Sales attribution claims" in [m.label for m in app.metric]
    assert "True answer" not in app.dataframe[0].value.columns
    app.toggle(key="reveal").set_value(True).run()
    assert "True answer" in app.dataframe[0].value.columns


def test_missing_key_gives_help_instead_of_a_crash(app):
    app.radio(key="source").set_value("Klaviyo test account").run()
    assert not app.exception
    assert any("Couldn't read from Klaviyo" in e.value for e in app.error)
