# Jarvis

Personal assistant CLI on the Claude API (Python, uv, src layout).

## Commands

- Install: `uv sync`
- Test: `uv run pytest --cov` (coverage must stay at or above 85%)
- Lint and types: `uv run ruff check . && uv run ruff format --check . && uv run mypy`

All three must pass before a change is done; CI runs the same commands.

## Rules

- Tests never call the real API. Use `tests/fakes.py` (`FakeClient`, `text_turn`, `tool_turn`) for the
  agent loop, and `httpx2.MockTransport` when the real SDK must be exercised.
- `Jarvis.history` is append-only: pass each assistant `response.content` back unchanged, and roll back
  to the turn's checkpoint on refusal or error. Never edit or drop earlier blocks.
- Validate every tool input with its pydantic model before running the handler.
- Keep `uv.lock` in sync (`uv lock`) when dependencies change; CI uses `uv sync --locked`.
