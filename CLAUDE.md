# Jarvis

Personal assistant CLI on the Groq API (Python, pip, src layout). `GROQ_API_KEY` comes from the
environment or a `.env` file, which `cli.entry` loads.

## Commands

- Install, in a virtualenv: `pip install -r requirements-dev.txt -e .`
- Test: `pytest --cov` (coverage must stay at or above 85%). Set `JARVIS_TEST_DATABASE_URL` to a
  scratch Postgres database with pgvector, or the database tests skip and coverage falls short.
- Lint and types: `ruff check . && ruff format --check . && mypy`
- Benchmark: `python -m jarvis.bench retrieval` (no key). Run it when search, chunking or embeddings
  change, and update the README table. Never edit the test data to raise a score.

Lint, types and tests must pass before a change is done. There is no CI, so run them yourself.

## Rules

- Tests never call the real API. Use `tests/fakes.py` (`FakeClient`, `text_turn`, `tool_turn`) for the
  agent loop, and `httpx.MockTransport` with a real `groq.Groq` when the SDK must be exercised.
- `Jarvis.history` is append-only, in the OpenAI chat format: each assistant turn with its `tool_calls`,
  then one `tool` message per call. Roll back to the turn's checkpoint on a content-filter stop or error.
  Never edit or drop earlier messages.
- Validate every tool input with its pydantic model before running the handler.
- When dependencies change in `pyproject.toml`, regenerate the pins: `requirements.txt` is
  `pip freeze --exclude jarvis` from a fresh Python 3.11 venv after `pip install .`, and
  `requirements-dev.txt` adds the dev tools. Docker, Vercel and the dev container install from them.

## Deployment

Vercel only: `index.py` serves Streamlit at `/` and the API at `/api` (`jarvis.web`), configured by
`vercel.json`. Keep the function bundle under 500 MB; see "Deploying to Vercel" in the README.
