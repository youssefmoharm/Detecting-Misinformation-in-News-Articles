"""Eight linguistic and stylistic features used by the hybrid model.

This is the single source of truth for feature extraction. Both the
research pipeline (``step3_feature_engineering.py``) and the demo app import
it, so the features the model sees in the app are computed exactly the way
they were computed for training.
"""

from __future__ import annotations

import math
import re

FEATURE_NAMES: list[str] = [
    "sensationalism_score",
    "exclamation_ratio",
    "question_ratio",
    "caps_ratio",
    "avg_word_length",
    "type_token_ratio",
    "avg_sentence_length",
    "text_length",
]

FEATURE_LABELS: dict[str, str] = {
    "sensationalism_score": "Sensational words",
    "exclamation_ratio": "Exclamation marks",
    "question_ratio": "Question marks",
    "caps_ratio": "ALL-CAPS words",
    "avg_word_length": "Average word length",
    "type_token_ratio": "Lexical diversity",
    "avg_sentence_length": "Average sentence length",
    "text_length": "Article length (log chars)",
}

# 100+ word lexicon of alarm, conspiracy, outrage and clickbait vocabulary.
SENSATIONAL_WORDS: frozenset[str] = frozenset([
    # Alarm / urgency
    "shocking","unbelievable","explosive","breaking","urgent","bombshell",
    "alert","warning","danger","crisis","emergency","critical","immediate",
    "alarming","terrifying","horrifying","devastating","catastrophic",
    # Deception / conspiracy
    "hoax","conspiracy","secret","exposed","coverup","cover-up","whistleblower",
    "leaked","classified","hidden","suppressed","censored","banned","forbidden",
    "silenced","blackout","deepstate","deep-state","illuminati","cabal",
    # Outrage / emotion
    "outrage","scandal","lies","truth","corrupt","corruption","betrayal",
    "traitor","treason","criminal","illegal","fraud","rigged","stolen",
    "cheating","manipulation","propaganda","brainwash","indoctrination",
    # Sensational adjectives
    "insane","crazy","unreal","impossible","incredible","miraculous",
    "stunning","jaw-dropping","mind-blowing","eye-opening","groundbreaking",
    "unprecedented","historic","massive","enormous","gigantic","extreme",
    # Clickbait verbs
    "revealed","exposes","destroys","obliterates","annihilates","crushes",
    "slams","blasts","rips","tears","shreds","dismantles","debunks",
    "proves","confirms","admits","confesses","caught","busted","arrested",
    # Fear / threat
    "threat","attack","invasion","takeover","collapse","meltdown","disaster",
    "apocalypse","endgame","final","last","dying","dead","killed","murdered",
    # Political sensationalism
    "fake","hoax","witch-hunt","witch","hunt","deep","state","globalist",
    "elites","establishment","mainstream","narrative","agenda","plot"
])

_WORD_RE = re.compile(r"\b\w+\b")
_SENTENCE_RE = re.compile(r"[.!?]+")


def tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(str(text))


def tokenize_sentences(text: str) -> list[str]:
    return _SENTENCE_RE.split(str(text))


def extract_features(text: str) -> dict[str, float]:
    """Return the eight features for one article.

    The arithmetic matches the original step 3 script exactly (including the
    divide-by-one guards), so values line up with ``linguistic_features.csv``.
    """
    text = str(text)
    words = tokenize_words(text)
    sentences = tokenize_sentences(text)

    total_words = len(words) or 1
    total_chars = len(text) or 1
    total_sentences = len(sentences) or 1

    sens_count = sum(1 for w in words if w.lower() in SENSATIONAL_WORDS)
    caps_words = sum(1 for w in words if w.isupper())

    return {
        "sensationalism_score": sens_count / total_words,
        "exclamation_ratio": text.count("!") / total_chars,
        "question_ratio": text.count("?") / total_chars,
        "caps_ratio": caps_words / total_words,
        "avg_word_length": (sum(len(w) for w in words) / len(words)) if words else 0.0,
        "type_token_ratio": len(set(words)) / total_words,
        "avg_sentence_length": total_words / total_sentences,
        "text_length": math.log(total_chars + 1),
    }


def extract_many(texts) -> list[list[float]]:
    """Feature rows (in ``FEATURE_NAMES`` order) for an iterable of texts."""
    rows = []
    for t in texts:
        f = extract_features(t)
        rows.append([f[name] for name in FEATURE_NAMES])
    return rows
