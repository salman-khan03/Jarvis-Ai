# One image for every server: the API (default) and the Streamlit website (`jarvis-web`).
# For running locally or self-hosting; production runs on Vercel (index.py). CI builds and smoke-tests it.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY app ./app
COPY .streamlit/config.toml ./.streamlit/config.toml
RUN uv sync --locked --no-dev

COPY deploy/jarvis-api deploy/jarvis-web /usr/local/bin/
RUN chmod 755 /usr/local/bin/jarvis-api /usr/local/bin/jarvis-web \
    && useradd --create-home --uid 10001 jarvis
USER jarvis

ENV PATH="/app/.venv/bin:$PATH"
# PORT overrides the default 8000.
EXPOSE 8000
CMD ["jarvis-api"]
