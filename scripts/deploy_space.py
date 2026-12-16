"""Push the model and the demo to Hugging Face.

    export HF_TOKEN=...            # a token with write access
    python scripts/deploy_space.py --user <hf-username>

Uploads models/hybrid to <user>/misinfo-hybrid-roberta (and models/baseline
to <user>/misinfo-roberta-baseline if present), then creates or updates the
Docker Space <user>/second-read with the web demo and API.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
FUSION_NOTE = "It fuses the [CLS] vector with eight hand-written style features through a learned gate."
GITHUB = "https://github.com/youssefmoharm/Detecting-Misinformation-in-News-Articles"


def model_card(kind: str, result: dict) -> str:
    t = result.get("test", {})
    return f"""---
license: mit
language: en
library_name: pytorch
tags: [text-classification, fake-news, misinformation, roberta]
datasets: [welfake]
metrics: [accuracy, f1]
---

# {"RoBERTa + style-feature hybrid" if kind == "hybrid" else "RoBERTa baseline"} for WELFake

Binary classifier (0 = real, 1 = fake) fine-tuned from `{result.get("backbone")}` on the cleaned WELFake
split described in the [GitHub repo]({GITHUB}). {FUSION_NOTE if kind == "hybrid" else ""}

| test articles | accuracy | macro F1 |
|---|---|---|
| {t.get("n")} | {t.get("accuracy")} | {t.get("f1_macro")} |

Trained {result.get("epochs")} epochs, {result.get("max_len")} tokens, on {result.get("device")}.

This model reads writing style. It does not check facts, and it has only seen 2016-2017 US political news.

Load it with `misinfo.hybrid.Predictor("<this repo id>")` from the GitHub repo.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="Hugging Face username or org")
    ap.add_argument("--space", default="second-read")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN first (a write token from https://huggingface.co/settings/tokens).")
    api = HfApi(token=token)

    repos = {"hybrid": f"{args.user}/misinfo-hybrid-roberta", "baseline": f"{args.user}/misinfo-roberta-baseline"}
    for kind, repo in repos.items():
        folder = ROOT / "models" / kind
        if not (folder / "model.pt").exists():
            print(f"skip {kind}: {folder} not found")
            continue
        result = json.loads((ROOT / "results" / f"{kind}.json").read_text())
        (folder / "README.md").write_text(model_card(kind, result))
        api.create_repo(repo, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=str(folder), commit_message=f"Upload {kind} model")
        print(f"model: https://huggingface.co/{repo}")

    space_id = f"{args.user}/{args.space}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for f in ("app.py", "Dockerfile", "requirements.txt", "README.md"):
            shutil.copy(ROOT / "space" / f, tmp / f)
        shutil.copytree(ROOT / "src", tmp / "src")
        shutil.copytree(ROOT / "web", tmp / "web", ignore=shutil.ignore_patterns("config.js"))
        api.create_repo(space_id, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
        api.add_space_variable(space_id, "MODEL_REPO", repos["hybrid"])
        api.upload_folder(repo_id=space_id, repo_type="space", folder_path=str(tmp),
                          commit_message="Deploy from GitHub repo")
    print(f"space: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
