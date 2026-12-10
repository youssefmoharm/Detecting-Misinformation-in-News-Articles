import math

import pandas as pd
import pytest

from misinfo.features import FEATURE_NAMES, SENSATIONAL_WORDS, extract_features, extract_many


def test_returns_all_eight_features_in_order():
    f = extract_features("Hello world. This is a test.")
    assert list(f) == FEATURE_NAMES
    assert len(FEATURE_NAMES) == 8


def test_lexicon_has_100_plus_words():
    assert len(SENSATIONAL_WORDS) >= 100


def test_known_values():
    text = "SHOCKING news! Is it true?"
    f = extract_features(text)
    # words: SHOCKING, news, Is, it, true -> 5 words; 1 sensational (shocking); 1 caps (SHOCKING)
    assert f["sensationalism_score"] == pytest.approx(1 / 5)
    assert f["caps_ratio"] == pytest.approx(1 / 5)
    assert f["exclamation_ratio"] == pytest.approx(1 / len(text))
    assert f["question_ratio"] == pytest.approx(1 / len(text))
    assert f["avg_word_length"] == pytest.approx((8 + 4 + 2 + 2 + 4) / 5)
    assert f["type_token_ratio"] == pytest.approx(1.0)
    # re.split on [.!?]+ gives ["SHOCKING news", " Is it true", ""] -> 3 parts
    assert f["avg_sentence_length"] == pytest.approx(5 / 3)
    assert f["text_length"] == pytest.approx(math.log(len(text) + 1))


def test_empty_and_non_string_inputs_do_not_crash():
    for value in ["", "   ", None, 12345]:
        f = extract_features(value)
        assert all(math.isfinite(v) for v in f.values())


def test_feature_ranges_match_training_csv_scale():
    df = pd.read_csv("linguistic_features.csv", nrows=500)
    rows = extract_many(["A calm, factual sentence about a council budget vote on Tuesday."])
    assert len(rows[0]) == 8
    # avg word length and log length sit within the dataset's observed range
    assert df["avg_word_length"].min() <= rows[0][4] <= df["avg_word_length"].max()
    assert df["text_length"].min() <= rows[0][7] <= df["text_length"].max()
