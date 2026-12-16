import pytest

from misinfo import classical, metrics


def test_learns_toy_task(toy_model, toy_corpus):
    texts, labels = toy_corpus
    assert (toy_model.predict(texts) == labels).mean() >= 0.85
    assert toy_model.predict_proba(["SHOCKING!! The elites are EXPOSED!!"])[0] > 0.5
    wire = "Officials said on Tuesday that exports rose 2 percent in March, according to a statement from the ministry."
    assert toy_model.predict_proba([wire])[0] < 0.5


def test_explain_is_consistent(toy_model):
    text = "BREAKING: the ministry said the hoax was EXPOSED!"
    e = toy_model.explain(text)
    assert 0 <= e["p_fake"] <= 1
    assert all(t["contribution"] > 0 for t in e["toward_fake"])
    assert all(t["contribution"] < 0 for t in e["toward_real"])
    assert len(e["style"]) == 8


def test_json_export_matches_sklearn(toy_model, tmp_path):
    path = tmp_path / "m.json"
    toy_model.export_json(path)
    m = classical.load_json_model(path)
    for text in ["SHOCKING news!!", "Officials said on Monday.", "mixed: the elites said on Tuesday", ""]:
        assert classical.score_with_json(m, text) == pytest.approx(toy_model.predict_proba([text])[0], abs=2e-4)


def test_metrics_summary():
    s = metrics.summarize([0, 0, 1, 1], [0, 1, 1, 1])
    assert s["accuracy"] == 0.75
    assert s["confusion_matrix"] == [[1, 1], [0, 2]]
    assert s["per_class"]["fake"]["recall"] == 1.0
