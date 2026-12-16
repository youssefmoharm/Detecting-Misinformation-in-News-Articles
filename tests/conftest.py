import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402

FAKE_STYLE = [
    "SHOCKING! The deep state cover-up EXPOSED, you won't believe what they hid!!",
    "BREAKING: Corrupt elites caught in massive hoax. Share before it's banned!",
    "Unbelievable bombshell: the mainstream media lies again! Wake up people!",
    "They don't want you to know this secret. The globalist agenda is EXPOSED!!",
] * 10
WIRE_STYLE = [
    "The finance ministry said on Tuesday that inflation slowed to 3.1 percent in March, in line with forecasts.",
    "Lawmakers approved the spending bill on Thursday after weeks of negotiation, a spokesman for the committee said.",
    "The company reported quarterly revenue of $4.2 billion, up 6 percent from a year earlier, it said in a statement.",
    "Officials said on Monday the talks would resume next week in Geneva, according to a statement from the ministry.",
] * 10


@pytest.fixture(scope="session")
def toy_corpus():
    texts = FAKE_STYLE + WIRE_STYLE
    labels = [1] * len(FAKE_STYLE) + [0] * len(WIRE_STYLE)
    return texts, labels


@pytest.fixture(scope="session")
def toy_model(toy_corpus):
    import misinfo.classical as c
    from misinfo.classical import ClassicalModel

    texts, labels = toy_corpus
    original = c.make_vectorizer

    def small(max_features=30000):
        v = original(max_features)
        v.set_params(min_df=1, max_df=1.0)
        return v

    c.make_vectorizer = small
    try:
        return ClassicalModel.fit(texts, labels, C=10.0)
    finally:
        c.make_vectorizer = original
