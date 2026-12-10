# syntax=docker/dockerfile:1

# --- Build: install Jarvis and its locked dependencies into a virtualenv ---------------
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# --- Runtime: just Python and the virtualenv, running as a non-root user --------------
FROM python:3.13-slim

RUN useradd --create-home --uid 10001 jarvis
COPY --from=builder /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    JARVIS_HOME=/home/jarvis/.jarvis

USER jarvis
WORKDIR /home/jarvis
VOLUME ["/home/jarvis/.jarvis"]

ENTRYPOINT ["jarvis"]
CMD ["chat"]
