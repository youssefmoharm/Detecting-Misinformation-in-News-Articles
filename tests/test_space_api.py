import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def client(monkeypatch, tmp_path):
    # Mimic the Space layout: app.py next to src/ and web/.
    for name in ("src", "web"):
        (tmp_path / name).symlink_to(ROOT / name)
    (tmp_path / "app.py").write_text((ROOT / "space" / "app.py").read_text())
    monkeypatch.delenv("MODEL_REPO", raising=False)
    spec = importlib.util.spec_from_file_location("space_app", tmp_path / "app.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["space_app"] = mod
    spec.loader.exec_module(mod)
    return TestClient(mod.app)


def test_serves_page_and_falls_back_without_model(client):
    assert client.get("/").status_code == 200
    assert "Second" in client.get("/").text
    assert client.get("/config.js").text.strip() == "window.SECOND_READ = { api: null };"
    assert client.get("/api/health").json()["model"] is None
    r = client.post("/api/analyze", json={"title": "", "text": "Some article text."})
    assert r.status_code == 503


def test_validates_input(client):
    assert client.post("/api/analyze", json={"title": "x"}).status_code == 422
