from __future__ import annotations

from typing import Dict, Sequence

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def summarize(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict:
    """Accuracy, macro P/R/F1, per-class scores and the confusion matrix."""
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(mp), 4),
        "recall_macro": round(float(mr), 4),
        "f1_macro": round(float(mf), 4),
        "per_class": {
            name: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                   "f1": round(float(f[i]), 4), "support": int(support[i])}
            for i, name in enumerate(["real", "fake"])
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "n": int(len(y_true)),
    }
