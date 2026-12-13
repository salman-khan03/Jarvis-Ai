# Jarvis

Personal assistant CLI on the Groq API (Python, uv, src layout). `GROQ_API_KEY` comes from the
environment or a `.env` file, which `cli.entry` loads.

## Commands

- Install: `uv sync`
- Test: `uv run pytest --cov` (coverage must stay at or above 85%)
- Lint and types: `uv run ruff check . && uv run ruff format --check . && uv run mypy`

All three must pass before a change is done; CI runs the same commands.

## Rules

- Tests never call the real API. Use `tests/fakes.py` (`FakeClient`, `text_turn`, `tool_turn`) for the
  agent loop, and `httpx.MockTransport` with a real `groq.Groq` when the SDK must be exercised.
- `Jarvis.history` is append-only, in the OpenAI chat format: each assistant turn with its `tool_calls`,
  then one `tool` message per call. Roll back to the turn's checkpoint on a content-filter stop or error.
  Never edit or drop earlier messages.
- Validate every tool input with its pydantic model before running the handler.
- Keep `uv.lock` in sync (`uv lock`) when dependencies change; CI uses `uv sync --locked`.

## Deployment

Vercel only: `index.py` serves Streamlit at `/` and the API at `/api` (`jarvis.web`), configured by
`vercel.json`. Keep the function bundle under 500 MB; see "Deploying to Vercel" in the README.
