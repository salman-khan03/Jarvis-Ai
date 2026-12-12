# Jarvis

Personal assistant on the Claude API (Python, uv, src layout): a CLI and a Streamlit web app
(`webapp/streamlit_app.py`). Notes go to `~/.jarvis/memory.json`, or to Postgres when
`JARVIS_DATABASE_URL` is set. Documents for `search_documents` go to `~/.jarvis/documents.json`,
or to Pinecone when `PINECONE_API_KEY` is set. Remote MCP servers come from `JARVIS_MCP_SERVERS`
(sent through the Claude API's MCP connector); `jarvis mcp` serves the tools over stdio (`src/jarvis/mcp_server.py`).

## Commands

- Install: `uv sync --all-extras` (the tests need the `web`, `postgres`, `pinecone` and `mcp` extras)
- Test: `uv run pytest --cov` (coverage must stay at or above 85%). Set
  `JARVIS_TEST_DATABASE_URL` to a scratch Postgres database to run the Postgres note-store tests too.
- Lint and types: `uv run ruff check . && uv run ruff format --check . && uv run mypy`

All three must pass before a change is done; CI runs the same commands.

## Rules

- Tests never call the real API. Use `tests/fakes.py` (`FakeClient`, `text_turn`, `tool_turn`) for the
  agent loop, and `httpx2.MockTransport` when the real SDK must be exercised.
- `Jarvis.history` is append-only: pass each assistant `response.content` back unchanged, and roll back
  to the turn's checkpoint on refusal or error. Never edit or drop earlier blocks.
- Tests never call Pinecone. Use `tests/pinecone_fakes.py` (`FakePinecone`); it binds every call
  to the real SDK signature, so extend it there when the store uses a new SDK method.
- Validate every tool input with its pydantic model before running the handler.
- When a runtime or `web` dependency changes, update `webapp/requirements.txt` too: Community Cloud
  installs that file, and `tests/test_web.py` fails if it misses a package.
- Keep `uv.lock` in sync (`uv lock`) when dependencies change; CI uses `uv sync --locked`.
