"""Vercel entry point: the Streamlit website at `/` and the REST API at `/api`.

Vercel finds `index.py` at the repo root and serves its ASGI `app`. Run the same app
locally with:  uv run uvicorn index:app --port 8000
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Import from src/ even if the build installed only the dependencies, not this project.
sys.path.insert(0, str(ROOT / "src"))

from jarvis.api import create_app_from_env  # noqa: E402
from jarvis.web import create_web_app  # noqa: E402

app = create_web_app(ROOT / "app" / "streamlit_app.py", create_app_from_env())
