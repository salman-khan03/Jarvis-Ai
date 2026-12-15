# One image for every server: the API (default) and the Streamlit website (`jarvis-web`).
# For running locally or self-hosting; production runs on Vercel (index.py). CI builds and smoke-tests it.
FROM python:3.13-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
RUN python -m venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# Dependencies first, at their pinned versions, so code changes don't reinstall them.
COPY requirements.txt ./
RUN pip install --compile -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY .streamlit/config.toml ./.streamlit/config.toml
RUN pip install --compile --no-deps .

COPY deploy/jarvis-api deploy/jarvis-web /usr/local/bin/
RUN chmod 755 /usr/local/bin/jarvis-api /usr/local/bin/jarvis-web \
    && useradd --create-home --uid 10001 jarvis
USER jarvis

# PORT overrides the default 8000.
EXPOSE 8000
CMD ["jarvis-api"]
