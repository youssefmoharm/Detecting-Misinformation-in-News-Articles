import math

import pytest

from misinfo import features


def test_feature_order_and_count():
    assert len(features.FEATURE_NAMES) == 8
    row = features.extract("Hello world.")
    assert list(row) == features.FEATURE_NAMES


def test_known_values():
    text = "BREAKING news! Is this real? It is."
    f = features.extract(text)
    n_chars = len(text)
    assert f["exclamation_ratio"] == pytest.approx(1 / n_chars)
    assert f["question_ratio"] == pytest.approx(1 / n_chars)
    # words: BREAKING news Is this real It is -> 7, one all-caps, one sensational
    assert f["caps_ratio"] == pytest.approx(1 / 7)
    assert f["sensationalism_score"] == pytest.approx(1 / 7)
    # 'is' and 'Is' are different types: case-sensitive like the original
    assert f["type_token_ratio"] == pytest.approx(7 / 7)
    assert f["text_length"] == pytest.approx(math.log(n_chars + 1))
    # split on [.!?]+ gives 4 pieces (last one empty)
    assert f["avg_sentence_length"] == pytest.approx(7 / 4)


def test_empty_and_none_do_not_crash():
    for t in ("", None, "   ", "!!!"):
        f = features.extract(t)
        assert all(math.isfinite(v) for v in f.values())


def test_caps_rule_matches_isupper_for_ascii():
    for w in ["USA", "A1", "U_S", "Usa", "123", "_"]:
        assert features._is_caps_word(w) == w.isupper()


def test_matrix_shape():
    m = features.extract_matrix(["a b c", "d e f!"])
    assert m.shape == (2, 8)
