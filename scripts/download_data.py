"""Fetch WELFake_Dataset.csv into data/.

Tries the official Kaggle copy first (needs `pip install kagglehub`; works
without an API key for this public dataset on Kaggle and Colab). Falls back to
a public GitHub LFS mirror of the same file, checked against a known SHA-256.

    python scripts/download_data.py
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "WELFake_Dataset.csv"

KAGGLE_DATASET = "saurabhshahane/fake-news-classification"
MIRROR_URL = ("https://media.githubusercontent.com/media/vamshinenavath/Fake-News-Detection/"
              "HEAD/datasets/WELFake_Dataset.csv.zip")
MIRROR_SHA256 = "9093db98fd9a7b0c578e91aa5647e38dbb679945e60097e68ea1dd9968ac10a6"


def from_kaggle() -> bool:
    try:
        import kagglehub
    except ImportError:
        return False
    try:
        folder = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    except Exception as err:  # network, auth, rate limit
        print(f"kagglehub failed: {err}")
        return False
    hits = list(folder.rglob("WELFake_Dataset.csv"))
    if not hits:
        return False
    shutil.copy(hits[0], DEST)
    return True


def from_mirror() -> bool:
    tmp = DEST.with_suffix(".zip")
    print(f"downloading {MIRROR_URL}")
    urllib.request.urlretrieve(MIRROR_URL, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != MIRROR_SHA256:
        tmp.unlink()
        print(f"checksum mismatch ({digest}); refusing to use the file")
        return False
    with zipfile.ZipFile(tmp) as z:
        with z.open("WELFake_Dataset.csv") as src, open(DEST, "wb") as dst:
            shutil.copyfileobj(src, dst)
    tmp.unlink()
    return True


def main() -> int:
    DEST.parent.mkdir(exist_ok=True)
    if DEST.exists():
        print(f"{DEST} already exists")
        return 0
    if not (from_kaggle() or from_mirror()):
        print("Could not download the dataset. Get it by hand from "
              f"https://www.kaggle.com/datasets/{KAGGLE_DATASET} and put it at {DEST}")
        return 1
    print(f"saved {DEST} ({DEST.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
