"""The hosted app: Streamlit at `/`, the API under `/api`, with the visitor's real address."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from streamlit import config as st_config

from jarvis.web import create_web_app


@pytest.fixture
def api() -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/whoami")
    def whoami(request: Request) -> dict[str, str]:
        return {"client": request.client.host if request.client else "unknown"}

    return app


def test_serves_streamlit_and_mounts_the_api(
    tmp_path: Path, api: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    # st.App pins the main script path process-wide; restore it for the other Streamlit tests.
    monkeypatch.setattr(st_config, "_main_script_path", None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    script = tmp_path / "page.py"
    script.write_text("import streamlit as st\nst.write('hi')\n", encoding="utf-8")

    app = create_web_app(script, api)
    # Pages import their sibling modules, as `streamlit run` allows.
    assert str(tmp_path.resolve()) in sys.path

    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        assert client.get("/_stcore/health").status_code == 200
        # Behind Vercel's edge the peer is the proxy; the visitor is in X-Forwarded-For.
        seen = client.get("/api/whoami", headers={"X-Forwarded-For": "203.0.113.7"})
        assert seen.json() == {"client": "203.0.113.7"}
