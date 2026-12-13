"""Streamlit entry point at the repo root, where Streamlit looks by default.

Runs the website in app/streamlit_app.py:  uv run streamlit run streamlit_app.py
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app"
# The pages import their siblings (hud, views) and the jarvis package from src/.
for folder in (APP, ROOT / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

runpy.run_path(str(APP / "streamlit_app.py"), run_name="__main__")
