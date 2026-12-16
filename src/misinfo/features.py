"""Eight hand-written style features.

These are deliberately simple so the exact same numbers can be reproduced in
the browser (web/app.js). If you change anything here, change the JS port too;
tests/test_web_parity.py checks that both agree.

Tokenisation is ASCII-only on purpose: Python's ``\\w`` is Unicode-aware but
JavaScript's is not, and the two must match.
"""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List

import numpy as np

WORD_RE = re.compile(r"[A-Za-z0-9_]+")
SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")

FEATURE_NAMES: List[str] = [
    "sensationalism_score",
    "exclamation_ratio",
    "question_ratio",
    "caps_ratio",
    "avg_word_length",
    "type_token_ratio",
    "avg_sentence_length",
    "text_length",
]

# Words that show up far more often in clickbait and hyper-partisan writing
# than in wire-service copy. Hyphenated entries from the original list were
# dropped because the tokenizer splits on hyphens and they could never match.
SENSATIONAL_WORDS = frozenset(
    """
    shocking unbelievable explosive breaking urgent bombshell alert warning danger
    crisis emergency critical immediate alarming terrifying horrifying devastating
    catastrophic hoax conspiracy secret exposed coverup whistleblower leaked
    classified hidden suppressed censored banned forbidden silenced blackout
    deepstate illuminati cabal outrage scandal lies truth corrupt corruption
    betrayal traitor treason criminal illegal fraud rigged stolen cheating
    manipulation propaganda brainwash indoctrination insane crazy unreal impossible
    incredible miraculous stunning groundbreaking unprecedented historic massive
    enormous gigantic extreme revealed exposes destroys obliterates annihilates
    crushes slams blasts rips tears shreds dismantles debunks proves confirms
    admits confesses caught busted arrested threat attack invasion takeover
    collapse meltdown disaster apocalypse endgame final last dying dead killed
    murdered fake witch hunt deep state globalist elites establishment mainstream
    narrative agenda plot
    """.split()
)


def tokenize_words(text: str) -> List[str]:
    return WORD_RE.findall(text)


def _is_caps_word(word: str) -> bool:
    # Same rule as str.isupper() for ASCII: at least one cased letter, none lower.
    return any("A" <= c <= "Z" for c in word) and not any("a" <= c <= "z" for c in word)


def extract(text: str) -> Dict[str, float]:
    """Return the eight features for one document."""
    text = "" if text is None else str(text)
    words = tokenize_words(text)
    n_words = len(words) or 1
    n_chars = len(text) or 1
    n_sentences = len(SENTENCE_SPLIT_RE.split(text)) or 1

    lowered = [w.lower() for w in words]
    return {
        "sensationalism_score": sum(w in SENSATIONAL_WORDS for w in lowered) / n_words,
        "exclamation_ratio": text.count("!") / n_chars,
        "question_ratio": text.count("?") / n_chars,
        "caps_ratio": sum(_is_caps_word(w) for w in words) / n_words,
        "avg_word_length": (sum(len(w) for w in words) / len(words)) if words else 0.0,
        "type_token_ratio": len(set(words)) / n_words,
        "avg_sentence_length": len(words) / n_sentences,
        "text_length": math.log(n_chars + 1),
    }


def extract_matrix(texts: Iterable[str]) -> np.ndarray:
    """Feature matrix of shape (n_docs, 8), columns in FEATURE_NAMES order."""
    rows = [extract(t) for t in texts]
    return np.array([[r[name] for name in FEATURE_NAMES] for r in rows], dtype=np.float64)
