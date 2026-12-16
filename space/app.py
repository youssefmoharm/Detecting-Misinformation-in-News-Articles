"""Hugging Face Space: serves the web demo plus a JSON API backed by the
fine-tuned hybrid model.

    POST /api/analyze   {"title": "...", "text": "..."}  ->  same shape as web/js/model.js
    GET  /api/health

MODEL_REPO (env var / Space variable) picks the model, e.g. "youssefmoharm/misinfo-hybrid-roberta".
If it is unset or fails to load, the API answers 503 and the page falls back to
the in-browser linear model, so the Space never shows a dead page.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from misinfo.data import combine, strip_source_markers  # noqa: E402

log = logging.getLogger("second-read")
logging.basicConfig(level=logging.INFO)

MODEL_REPO = os.environ.get("MODEL_REPO", "").strip()
WEB = HERE / "web"

predictor = None
load_error = None
if MODEL_REPO:
    try:
        import torch

        torch.set_num_threads(max(1, os.cpu_count() or 1))
        from misinfo.hybrid import Predictor

        predictor = Predictor(MODEL_REPO)
        log.info("loaded %s", predictor.name)
    except Exception as err:  # keep serving the static demo
        load_error = repr(err)
        log.exception("could not load %s", MODEL_REPO)

app = FastAPI(title="Second Read", docs_url="/api/docs", openapi_url="/api/openapi.json")


class Article(BaseModel):
    title: str = Field("", max_length=500)
    text: str = Field(..., min_length=1, max_length=60_000)


@app.get("/api/health")
def health():
    return {"model": predictor.name if predictor else None, "model_repo": MODEL_REPO or None, "error": load_error}


@app.post("/api/analyze")
def analyze(article: Article):
    if predictor is None:
        raise HTTPException(503, "transformer model not loaded; the page will use the in-browser model")
    title, text = strip_source_markers(article.title, article.text)
    return predictor.analyze(combine(title, text))


@app.get("/config.js")
def config():
    api = '""' if predictor is not None else "null"
    return PlainTextResponse(f"window.SECOND_READ = {{ api: {api} }};", media_type="application/javascript")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/", StaticFiles(directory=WEB), name="web")
