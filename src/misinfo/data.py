"""Loading, cleaning and splitting WELFake.

Two things in the raw data make scores look better than they should:

1. Near-every real article from Reuters starts with a dateline such as
   ``WASHINGTON (Reuters) -``. A model can reach ~90% accuracy by spotting the
   word "Reuters" alone. We strip those datelines and outlet suffixes in
   titles ("... - The New York Times", "... - Breitbart").
2. Thousands of rows are exact duplicates. If a duplicate lands in both train
   and test, the test score is inflated. We drop duplicates before splitting.

Label convention (checked against the data, not the Kaggle description, which
has it backwards): 1 = fake, 0 = real.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_NAMES = {0: "real", 1: "fake"}
SEED = 42

_DATELINE_RE = re.compile(
    r"^\s*(?:[A-Z][A-Za-z.'/-]*(?:[ ,]+[A-Z][A-Za-z.'/-]*){0,5}\s*)?\((?:Reuters|AP|AFP)\)\s*[-–—]?\s*"
)
_INLINE_AGENCY_RE = re.compile(r"\((?:Reuters|AP|AFP)\)")
# Photo-credit and share-button lines left over from scraping. They only appear
# in some sources, so a model learns "has a photo credit" instead of anything
# about the writing.
_SCRAPE_ARTIFACT_RE = re.compile(
    r"(?im)^.*\b(?:featured image|image via|photo by|getty images|image credit|"
    r"photo credit|screenshot via|screen capture)\b.*$"
)
_TITLE_OUTLET_RE = re.compile(
    r"\s+[-–—|]\s+(?:The New York Times|Breitbart|Reuters|The Onion|Fox News|CNN)\s*$",
    re.IGNORECASE,
)


def strip_source_markers(title: str, text: str) -> tuple[str, str]:
    title = _TITLE_OUTLET_RE.sub("", title or "").strip()
    text = _DATELINE_RE.sub("", text or "", count=1)
    text = _INLINE_AGENCY_RE.sub("", text)
    text = _SCRAPE_ARTIFACT_RE.sub("", text).strip()
    return title, text


def combine(title: str, text: str) -> str:
    """The model input: headline, blank line, body."""
    title, text = (title or "").strip(), (text or "").strip()
    return f"{title}\n\n{text}" if title else text


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[df["label"].isin([0, 1])]

    stripped = [strip_source_markers(t, x) for t, x in zip(df["title"], df["text"])]
    df["title"] = [s[0] for s in stripped]
    df["text"] = [s[1] for s in stripped]
    df["content"] = [combine(t, x) for t, x in stripped]

    # Very short bodies are mostly scraping failures ("Featured image via..." only).
    df = df[df["text"].str.split().str.len().fillna(0) >= 20]
    df = df.drop_duplicates(subset="content")
    # If the same body appears with different labels, nobody knows the answer.
    conflict = df.groupby("text")["label"].transform("nunique") > 1
    df = df[~conflict].drop_duplicates(subset="text")
    return df[["title", "text", "content", "label"]].reset_index(drop=True).astype({"label": int})


def load_welfake(path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    missing = {"title", "text", "label"} - set(raw.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return clean(raw)


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def split(df: pd.DataFrame, seed: int = SEED) -> Splits:
    """Stratified 70 / 15 / 15 split. Same seed, same split, on every machine."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=seed)
    return Splits(train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True))
