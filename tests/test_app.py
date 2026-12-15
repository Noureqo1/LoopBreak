"""Headless tests of the Streamlit UI (app/main.py) using streamlit.testing.v1.AppTest."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from driftoff.synthetic import ARCHETYPES

APP = str(Path(__file__).resolve().parent.parent / "app" / "main.py")
JARGON = ("eigen", "stationary", "spectral", "perron", "matrix", "lambda")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTOFF_LOG", str(tmp_path / "my_log.csv"))  # never touch the real personal log
    return AppTest.from_file(APP, default_timeout=60)


def texts(node):
    """Every visible string under a node of the AppTest element tree."""
    out = []
    for attr in ("value", "label", "body"):
        v = getattr(node, attr, None)
        if isinstance(v, str):
            out.append(v)
    for child in getattr(node, "children", {}).values():
        out.extend(texts(child))
    return out


@pytest.mark.parametrize("name", list(ARCHETYPES))
def test_each_preset_renders_without_errors(app, name):
    app.run()
    app.selectbox(key="preset").set_value(name).run()
    assert not app.exception
    assert not app.error
    body = " ".join(texts(app.main))
    assert "h/day" in body or "hours" in body
    assert "min/day" in body  # the top fixes are shown


def test_main_view_has_no_math_jargon(app):
    app.run()
    for tab in app.tabs:
        if tab.label == "Show the math":
            continue
        words = " ".join(texts(tab)).lower()
        assert not [w for w in JARGON if w in words], tab.label


def test_math_tab_shows_the_theorem_quantities(app):
    app.run()
    math = next(t for t in app.tabs if t.label == "Show the math")
    words = " ".join(texts(math)).lower()
    assert "stationary" in words and "eigenvalue" in words and "primitive" in words


def test_what_if_slider_changes_the_payoff(app):
    app.run()
    before = " ".join(texts(app.main))
    app.slider(key="lever_0").set_value(20.0).run()
    assert not app.exception
    after = " ".join(texts(app.main))
    assert before != after


def test_check_in_button_writes_the_log(app, tmp_path):
    app.run()
    app.button(key="checkin_Deep Work").click().run()
    assert not app.exception
    log = tmp_path / "my_log.csv"
    assert log.exists() and "Deep Work" in log.read_text()


def test_empty_personal_log_is_explained(app):
    app.run()
    app.radio(key="source").set_value("My check-in log").run()
    assert not app.exception
    assert any("check" in i.value.lower() for i in app.info)
