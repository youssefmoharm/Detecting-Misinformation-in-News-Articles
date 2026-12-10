import numpy as np
import pandas as pd
import pytest

from misinfo.features import FEATURE_NAMES
from misinfo.style_model import analyse_text, load_features, train_style_model


@pytest.fixture(scope="module")
def full_model():
    return train_style_model(load_features())


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 8)) + y[:, None] * 1.5
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["label"] = y
    return df


def test_load_features_validates_columns(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_features(p)


def test_load_features_rejects_bad_labels(tmp_path):
    df = _toy(10)
    df.loc[0, "label"] = 7
    p = tmp_path / "labels.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="label"):
        load_features(p)


def test_duplicates_removed_before_split():
    df = _toy(200)
    doubled = pd.concat([df, df.iloc[:50]], ignore_index=True)
    m = train_style_model(doubled, kind="logistic_regression")
    assert m.dataset.rows_raw == 250
    assert m.dataset.duplicates_removed == 50
    assert m.test_size == 40  # 20% of the 200 unique rows


@pytest.mark.parametrize("kind", ["gradient_boosting", "logistic_regression"])
def test_toy_data_is_learnable(kind):
    m = train_style_model(_toy(), kind=kind)
    assert m.metrics["roc_auc"] > 0.9


def test_unknown_kind():
    with pytest.raises(ValueError):
        train_style_model(_toy(), kind="magic")


def test_real_dataset_metrics_are_plausible(full_model):
    m = full_model
    assert m.dataset.duplicates_removed > 0
    assert 0.7 < m.metrics["accuracy"] < 0.95
    assert m.metrics["roc_auc"] > 0.8
    assert sum(map(sum, m.confusion)) == m.test_size


def test_clickbait_scores_more_fake_than_wire_copy(full_model):
    clickbait = "SHOCKING!!! The secret hoax EXPOSED! Why is the mainstream media silent? Share before it is censored!"
    wire = (
        "The city council approved a revised transport budget on Tuesday after a three-hour session. "
        "The plan allocates additional funding to bus maintenance and extends two routes to the northern districts."
    )
    assert analyse_text(full_model, clickbait)["p_fake"] > analyse_text(full_model, wire)["p_fake"]


def test_explanation_shape_and_sign(full_model):
    r = analyse_text(full_model, "BREAKING!!! Bombshell conspiracy exposed!!!")
    exp = r["explanation"]
    assert set(exp["feature"]) == set(FEATURE_NAMES)
    top = exp.iloc[0]
    assert top["push_towards_fake"] > 0
    assert r["label"] in {"Fake", "Real"}
