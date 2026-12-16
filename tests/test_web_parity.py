"""Runs web/js/model.js under Node and checks it gives the same scores as the
Python reference. Catches any drift between the browser and training code."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from misinfo import classical, features

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")

TEXTS = [
    "SHOCKING!!! The deep state is EXPOSED. Share before it's BANNED?",
    "WASHINGTON - Lawmakers said on Tuesday they would vote on the bill next week.",
    "Café owners in São Paulo said prices rose — again. Naïve? Maybe!",
    "",
    "one",
]

RUNNER = """
import { readFileSync } from "node:fs";
import { LinearModel, styleFeatures } from "%s";
const model = new LinearModel(JSON.parse(readFileSync(process.argv[2], "utf8")));
const texts = JSON.parse(readFileSync(process.argv[3], "utf8"));
const out = texts.map((t) => ({ p: model.analyze(t).p_fake, f: styleFeatures(t, model.sensational) }));
console.log(JSON.stringify(out));
"""


def run_node(model_path, tmp_path):
    runner = tmp_path / "run.mjs"
    runner.write_text(RUNNER % (ROOT / "web" / "js" / "model.js").as_uri())
    texts = tmp_path / "texts.json"
    texts.write_text(json.dumps(TEXTS))
    res = subprocess.run([NODE, str(runner), str(model_path), str(texts)], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def check(model_path, tmp_path):
    m = classical.load_json_model(model_path)
    out = run_node(model_path, tmp_path)
    for text, js in zip(TEXTS, out):
        assert js["p"] == pytest.approx(classical.score_with_json(m, text), abs=1e-9)
        py = features.extract(text)
        for name in features.FEATURE_NAMES:
            assert js["f"][name] == pytest.approx(py[name], abs=1e-12), name


def test_toy_model_parity(toy_model, tmp_path):
    path = tmp_path / "m.json"
    toy_model.export_json(path)
    check(path, tmp_path)


def test_shipped_model_parity(tmp_path):
    path = ROOT / "web" / "model" / "model.json"
    if not path.exists():
        pytest.skip("web/model/model.json not built")
    check(path, tmp_path)
