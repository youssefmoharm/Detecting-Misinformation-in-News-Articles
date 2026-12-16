"""TF-IDF + style-feature logistic regression.

This is the model the live demo runs. It is small enough to export to JSON and
score in the browser, and it is fully explainable: every word and every style
feature gets a signed contribution to the final score.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import features

TOKEN_PATTERN = r"[a-z0-9]{2,}"  # mirrored in web/app.js


def make_vectorizer(max_features: int = 30000) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        token_pattern=TOKEN_PATTERN,
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.9,
        max_features=max_features,
        sublinear_tf=True,
        smooth_idf=True,
        norm="l2",
        dtype=np.float64,
    )


@dataclass
class ClassicalModel:
    vectorizer: TfidfVectorizer
    scaler: StandardScaler
    clf: LogisticRegression

    @classmethod
    def fit(cls, texts: Sequence[str], labels: Sequence[int], C: float = 4.0,
            max_features: int = 30000) -> "ClassicalModel":
        vec = make_vectorizer(max_features)
        X_text = vec.fit_transform(texts)
        scaler = StandardScaler().fit(features.extract_matrix(texts))
        X = sparse.hstack([X_text, scaler.transform(features.extract_matrix(texts))]).tocsr()
        clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear")
        clf.fit(X, labels)
        return cls(vec, scaler, clf)

    def _design(self, texts: Sequence[str]):
        style = self.scaler.transform(features.extract_matrix(texts))
        return sparse.hstack([self.vectorizer.transform(texts), style]).tocsr()

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """P(fake) for each text."""
        return self.clf.predict_proba(self._design(texts))[:, 1]

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return (self.predict_proba(texts) >= 0.5).astype(int)

    def explain(self, text: str, top_k: int = 8) -> Dict:
        """Signed contributions to the logit. Positive pushes toward fake."""
        row = self.vectorizer.transform([text])
        n_terms = len(self.vectorizer.vocabulary_)
        coef = self.clf.coef_[0]
        terms = self.vectorizer.get_feature_names_out()
        contribs = [(terms[j], float(v * coef[j])) for j, v in zip(row.indices, row.data)]
        contribs.sort(key=lambda kv: kv[1])
        style_raw = features.extract(text)
        style_scaled = self.scaler.transform(features.extract_matrix([text]))[0]
        style = [
            {"name": name, "value": style_raw[name], "contribution": float(style_scaled[i] * coef[n_terms + i])}
            for i, name in enumerate(features.FEATURE_NAMES)
        ]
        p = float(self.predict_proba([text])[0])
        return {
            "p_fake": p,
            "label": "fake" if p >= 0.5 else "real",
            "toward_fake": [{"term": t, "contribution": c} for t, c in reversed(contribs[-top_k:]) if c > 0],
            "toward_real": [{"term": t, "contribution": c} for t, c in contribs[:top_k] if c < 0],
            "style": style,
            "intercept": float(self.clf.intercept_[0]),
        }

    def export_json(self, path: str | Path, meta: Dict | None = None) -> None:
        """Write everything the browser needs to reproduce predict_proba exactly."""
        terms = self.vectorizer.get_feature_names_out()
        n_terms = len(terms)
        coef = self.clf.coef_[0]
        payload = {
            "format": "misinfo-linear-v1",
            "token_pattern": TOKEN_PATTERN,
            "ngram_range": [1, 2],
            "sublinear_tf": True,
            "vocab": {t: [round(float(self.vectorizer.idf_[i]), 5), round(float(coef[i]), 5)]
                      for i, t in enumerate(terms)},
            "style": {
                "names": features.FEATURE_NAMES,
                "mean": [round(float(x), 8) for x in self.scaler.mean_],
                "scale": [round(float(x), 8) for x in self.scaler.scale_],
                "coef": [round(float(x), 6) for x in coef[n_terms:]],
                "sensational_words": sorted(features.SENSATIONAL_WORDS),
            },
            "intercept": round(float(self.clf.intercept_[0]), 6),
            "meta": meta or {},
        }
        Path(path).write_text(json.dumps(payload, separators=(",", ":")))


def load_json_model(path: str | Path) -> Dict:
    return json.loads(Path(path).read_text())


def score_with_json(model: Dict, text: str) -> float:
    """Pure-Python scorer over the exported JSON. Used to test the export and
    as the reference implementation for web/app.js."""
    import math
    import re

    tokens = re.findall(model["token_pattern"], text.lower())
    grams: List[str] = list(tokens) + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
    counts: Dict[str, int] = {}
    for g in grams:
        if g in model["vocab"]:
            counts[g] = counts.get(g, 0) + 1
    weights = {g: (1 + math.log(c)) * model["vocab"][g][0] for g, c in counts.items()}
    norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
    z = model["intercept"] + sum(w / norm * model["vocab"][g][1] for g, w in weights.items())
    st = model["style"]
    raw = features.extract(text)
    for i, name in enumerate(st["names"]):
        z += (raw[name] - st["mean"][i]) / st["scale"][i] * st["coef"][i]
    return 1.0 / (1.0 + math.exp(-z))
