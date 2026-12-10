"""A lightweight style-only classifier trained on ``linguistic_features.csv``.

The fine-tuned RoBERTa weights are too large to keep in git, so the public
demo uses the eight linguistic features on their own. This module trains that
model in about a second, evaluates it honestly and explains single
predictions.

Honest evaluation matters here: WELFake contains thousands of duplicate
articles, which give identical feature rows. Rows are de-duplicated *before*
the train/test split so the same article can never appear on both sides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES, extract_features

DEFAULT_FEATURES_CSV = Path(__file__).resolve().parent.parent / "linguistic_features.csv"

LABEL_NAMES = {0: "Real", 1: "Fake"}  # step1 maps WELFake label 1 -> fake


@dataclass
class DatasetInfo:
    rows_raw: int
    rows_after_dedup: int
    duplicates_removed: int
    fake_share: float


@dataclass
class StyleModel:
    """A fitted classifier plus everything needed to explain a prediction."""

    model: object
    kind: str
    metrics: dict[str, float]
    confusion: list[list[int]]
    dataset: DatasetInfo
    class_means: pd.DataFrame  # rows: feature, columns: Real / Fake
    test_size: int
    linear: Pipeline | None = field(default=None, repr=False)

    def predict_proba_fake(self, features: dict[str, float]) -> float:
        row = pd.DataFrame([[features[n] for n in FEATURE_NAMES]], columns=FEATURE_NAMES)
        return float(self.model.predict_proba(row)[0, 1])

    def explain(self, features: dict[str, float]) -> pd.DataFrame:
        """Per-feature push towards Fake (+) or Real (-).

        Uses the logistic-regression companion model: each contribution is the
        standardised feature value times its coefficient, which is an exact
        additive decomposition of that model's log-odds.
        """
        assert self.linear is not None
        scaler: StandardScaler = self.linear.named_steps["scale"]
        clf: LogisticRegression = self.linear.named_steps["clf"]
        x = np.array([features[n] for n in FEATURE_NAMES], dtype=float)
        z = (x - scaler.mean_) / scaler.scale_
        contrib = z * clf.coef_[0]
        out = pd.DataFrame(
            {
                "feature": FEATURE_NAMES,
                "value": x,
                "typical_real": self.class_means["Real"].to_numpy(),
                "typical_fake": self.class_means["Fake"].to_numpy(),
                "push_towards_fake": contrib,
            }
        )
        return out.sort_values("push_towards_fake", key=np.abs, ascending=False).reset_index(drop=True)


def load_features(path: str | Path = DEFAULT_FEATURES_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in [*FEATURE_NAMES, "label"] if c not in df.columns]
    if missing:
        raise ValueError(f"Feature file is missing columns: {', '.join(missing)}")
    df = df[[*FEATURE_NAMES, "label"]].replace([np.inf, -np.inf], np.nan).dropna()
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError("label must be 0 (real) or 1 (fake)")
    return df


def _make_model(kind: str, random_state: int):
    if kind == "gradient_boosting":
        return HistGradientBoostingClassifier(random_state=random_state)
    if kind == "logistic_regression":
        return _make_linear(random_state)
    raise ValueError(f"Unknown model kind: {kind}")


def _make_linear(random_state: int) -> Pipeline:
    return Pipeline(
        [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=random_state))]
    )


def train_style_model(
    df: pd.DataFrame,
    kind: str = "gradient_boosting",
    test_size: float = 0.2,
    random_state: int = 42,
) -> StyleModel:
    rows_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    info = DatasetInfo(
        rows_raw=rows_raw,
        rows_after_dedup=len(df),
        duplicates_removed=rows_raw - len(df),
        fake_share=float(df["label"].mean()),
    )

    X, y = df[FEATURE_NAMES], df["label"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    model = _make_model(kind, random_state).fit(X_tr, y_tr)
    linear = model if kind == "logistic_regression" else _make_linear(random_state).fit(X_tr, y_tr)

    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_te, pred),
        "precision_fake": precision_score(y_te, pred, zero_division=0),
        "recall_fake": recall_score(y_te, pred, zero_division=0),
        "f1_fake": f1_score(y_te, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_te, proba),
    }
    means = X_tr.groupby(y_tr).mean().T.rename(columns=LABEL_NAMES)

    return StyleModel(
        model=model,
        kind=kind,
        metrics={k: float(v) for k, v in metrics.items()},
        confusion=confusion_matrix(y_te, pred, labels=[0, 1]).tolist(),
        dataset=info,
        class_means=means,
        test_size=len(y_te),
        linear=linear,
    )


def analyse_text(model: StyleModel, text: str) -> dict:
    """Features, fake probability and explanation for one article."""
    feats = extract_features(text)
    p_fake = model.predict_proba_fake(feats)
    return {
        "features": feats,
        "p_fake": p_fake,
        "label": "Fake" if p_fake >= 0.5 else "Real",
        "explanation": model.explain(feats),
    }
