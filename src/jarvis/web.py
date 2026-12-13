"""One ASGI app for hosting: the Streamlit website at `/` and the REST API at `/api`.

Vercel runs this as a single Python function (see `index.py` at the repo root), so the
website, the API and the mobile app's backend share one deployment and one URL.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from starlette.routing import Mount
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

API_PREFIX = "/api"


def create_web_app(script: Path, api: FastAPI) -> Any:
    """Serve the Streamlit `script` and mount `api` under `/api`.

    The API trusts `X-Forwarded-For` from any peer, so the per-visitor sign-in throttle sees
    each visitor's address instead of the proxy's. That is only safe behind a proxy that
    overwrites the header, as Vercel's edge does; don't expose this app directly.
    """
    import streamlit as st

    # `streamlit run` puts the script's folder on sys.path so pages can import their
    # siblings (app/hud.py, app/views.py); st.App does not, so do it here.
    folder = str(script.resolve().parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)

    api.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")
    return st.App(script, routes=[Mount(API_PREFIX, app=api)])
