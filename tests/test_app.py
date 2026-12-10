from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def test_analyse_sample_article():
    at = _app()
    at.selectbox[0].select("Clickbait-style post (illustrative)").run()
    at.button[0].click().run()
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Style verdict"] in {"Fake", "Real"}
    assert labels["Fake-style probability"].endswith("%")


def test_short_text_warns():
    at = _app()
    at.text_area[0].input("too short").run()
    at.button[0].click().run()
    assert any("at least a few sentences" in w.value for w in at.warning)


def test_other_pages_render():
    at = _app()
    for page in ["Model evaluation", "About"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
    at.sidebar.radio[0].set_value("Model evaluation").run()
    assert any(m.label == "ROC AUC" for m in at.metric)
