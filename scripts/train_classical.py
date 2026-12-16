"""Train the TF-IDF + style model on CPU, evaluate it, export it for the web demo.

    python scripts/train_classical.py --data data/WELFake_Dataset.csv

Takes a few minutes on a laptop. Writes:
    results/classical.json     test-set metrics (the numbers in the README)
    web/model/model.json       weights for the browser demo
    web/model/examples.json    held-out test articles for the demo's sample buttons
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from misinfo import data, metrics  # noqa: E402
from misinfo.classical import ClassicalModel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "WELFake_Dataset.csv"))
    ap.add_argument("--C", type=float, nargs="+", default=[1.0, 4.0, 16.0],
                    help="regularisation values to try; the best on validation is kept")
    ap.add_argument("--max-features", type=int, default=30000)
    ap.add_argument("--out-model", default=str(ROOT / "web" / "model" / "model.json"))
    ap.add_argument("--out-results", default=str(ROOT / "results" / "classical.json"))
    args = ap.parse_args()

    t0 = time.time()
    df = data.load_welfake(args.data)
    s = data.split(df)
    print(f"after cleaning: {len(df)} articles | train {len(s.train)} val {len(s.val)} test {len(s.test)}")

    best = None
    for C in args.C:
        m = ClassicalModel.fit(s.train["content"].tolist(), s.train["label"].tolist(), C=C,
                               max_features=args.max_features)
        f1 = metrics.summarize(s.val["label"], m.predict(s.val["content"].tolist()))["f1_macro"]
        print(f"  C={C:<5} val macro-F1 {f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, C, m)
    _, C, model = best

    test = metrics.summarize(s.test["label"], model.predict(s.test["content"].tolist()))
    # Style features alone, to show how much they carry on their own.
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from misinfo import features
    style_only = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    style_only.fit(features.extract_matrix(s.train["content"]), s.train["label"])
    style_test = metrics.summarize(s.test["label"], style_only.predict(features.extract_matrix(s.test["content"])))

    results = {
        "model": "tfidf(1-2gram) + 8 style features -> logistic regression",
        "C": C,
        "vocab_size": len(model.vectorizer.vocabulary_),
        "dataset": {"source": "WELFake", "after_cleaning": len(df),
                    "train": len(s.train), "val": len(s.val), "test": len(s.test)},
        "test": test,
        "style_features_only_test": style_test,
        "train_seconds": round(time.time() - t0, 1),
    }
    Path(args.out_results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_results).write_text(json.dumps(results, indent=2))
    print(json.dumps({"test": test, "style_only_acc": style_test["accuracy"]}, indent=2))

    out_model = Path(args.out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    model.export_json(out_model, meta={"test_accuracy": test["accuracy"], "test_f1_macro": test["f1_macro"],
                                       "n_test": test["n"], "trained_on": "WELFake (cleaned, 70% split)",
                                       "style_only_accuracy": style_test["accuracy"]})
    print(f"exported {out_model} ({out_model.stat().st_size / 1e6:.1f} MB)")

    # Sample articles for the demo, taken from the test split only.
    probs = model.predict_proba(s.test["content"].tolist())
    picks = []
    for label in (0, 1):
        sub = s.test[(s.test["label"] == label)].copy()
        sub["p"] = probs[sub.index]
        sub = sub[(sub["text"].str.len().between(600, 2500)) & (sub["title"].str.len() > 20)]
        confident = sub[(sub["p"] < 0.1) if label == 0 else (sub["p"] > 0.9)].head(2)
        unsure = sub[sub["p"].between(0.3, 0.7)].head(1)
        for _, r in pd.concat([confident, unsure]).iterrows():
            picks.append({"title": r["title"], "text": r["text"], "label": data.LABEL_NAMES[label],
                          "p_fake": round(float(r["p"]), 3)})
    (out_model.parent / "examples.json").write_text(json.dumps(picks, indent=1))
    print(f"wrote {len(picks)} examples")


if __name__ == "__main__":
    main()
