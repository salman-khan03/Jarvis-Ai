"""Streamlit entrypoint: `streamlit run webapp/streamlit_app.py` from the repository root.

Streamlit Community Cloud runs this file and installs `webapp/requirements.txt`, which takes
precedence over the files at the repository root. The Jarvis package itself is imported
from `src/` rather than installed.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from jarvis.web import run_app  # noqa: E402

run_app()
