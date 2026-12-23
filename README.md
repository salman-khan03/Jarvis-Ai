# Jarvis

[![CI](https://github.com/salman-khan03/Jarvis-Ai/actions/workflows/ci.yml/badge.svg)](https://github.com/salman-khan03/Jarvis-Ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![mypy: strict](https://img.shields.io/badge/mypy-strict-2a6db2)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A personal AI assistant for the terminal, built on the Groq API. Jarvis streams its
answers, calls local tools when a question needs them (clock, exact arithmetic, long-term
notes), and remembers what you tell it between sessions.

```text
you > remember that my passport expires in March 2029

jarvis >
  [tool: remember - ok]
Noted. I'll remember that your passport expires in March 2029.

you > what's 17.5% of 2,340?

jarvis >
  [tool: calculate - ok]
17.5% of 2,340 is 409.5.
```

The codebase is small (about 520 statements) and is built to the standard of a production
service: strict typing, 98% branch coverage, explicit handling for every way a turn can fail,
reproducible builds and a tag-driven release pipeline.

## Contents

- [Quick start](#quick-start)
- [Usage](#usage)
- [Configuration](#configuration)
- [Architecture](#architecture)
- [Design decisions](#design-decisions)
- [Failure handling](#failure-handling)
- [Security](#security)
- [Testing](#testing)
- [Benchmark](#benchmark)
- [Development](#development)
- [CI/CD and releases](#cicd-and-releases)
- [Deploying to Vercel](#deploying-to-vercel)
- [Known limitations](#known-limitations)
- [License](#license)

## Quick start

Requirements: Python 3.11+ and pip.

```bash
git clone https://github.com/salman-khan03/Jarvis-Ai.git jarvis && cd jarvis
```

Create a virtual environment and activate it (on Windows: `.venv\Scripts\activate`):

```bash
python3 -m venv .venv && source .venv/bin/activate
```

Install the pinned dependencies and Jarvis itself:

```bash
pip install -r requirements.txt -e .
```

Create an API key in the [Groq console](https://console.groq.com/keys) and put it in a `.env`
file in the project directory (it is gitignored):

```bash
echo "GROQ_API_KEY=gsk_..." > .env
```

Jarvis loads `.env` at startup, searching upward from the current directory. Variables already
set in the environment take precedence over the file, so `export GROQ_API_KEY=...` works too.

Start a conversation (with the virtual environment active):

```bash
jarvis
```

## Usage

| Command                     | What it does                                          |
|-----------------------------|-------------------------------------------------------|
| `jarvis` / `jarvis chat`    | interactive conversation                              |
| `jarvis ask "question"`     | answer one question and exit (scriptable)             |
| `jarvis notes`              | print saved notes (no API call)                       |
| `jarvis --version`          | print the version                                     |

In a chat, `/help` lists commands, `/notes` shows saved notes, `/reset` starts a new
conversation (notes are kept), and `/exit`, Ctrl-D or Ctrl-C quits. Ctrl-C while Jarvis is
answering cancels that answer only.

Exit codes make `jarvis ask` safe to use in scripts:

| Code | Meaning                                                              |
|------|----------------------------------------------------------------------|
| `0`  | success                                                              |
| `1`  | the request failed, the model was blocked by Groq's content filter, or the notes file is unreadable |
| `2`  | invalid configuration or command-line usage                          |

### Tools

| Tool               | Purpose                                                   | Side effects            |
|--------------------|-----------------------------------------------------------|-------------------------|
| `get_current_time` | current date and time in any IANA time zone               | none                    |
| `calculate`        | exact arithmetic: `+ - * / // % **`, `sqrt`, `log`, `sin`, `round`, `pi`, ... | none |
| `remember`         | save a note to long-term memory                           | writes the notes file   |
| `recall`           | search notes (every word must match, newest first)        | none                    |
| `forget`           | delete a note by id                                       | writes the notes file   |

Tool calls are shown on stderr (`[tool: recall - ok]`), so stdout carries only the answer.

## Configuration

All settings come from environment variables and are validated at startup; an invalid
value exits with code `2` and a message naming the variable.

| Variable            | Default           | Meaning                                                  |
|---------------------|-------------------|----------------------------------------------------------|
| `GROQ_API_KEY`      | (required)        | your Groq API key; read by the Groq SDK                  |
| `JARVIS_MODEL`      | `openai/gpt-oss-120b` | Groq model ID; it must support tool calling          |
| `JARVIS_EFFORT`     | (unset)           | `low`, `medium` or `high` reasoning effort, for models that support it (gpt-oss); unset sends nothing |
| `JARVIS_MAX_TOKENS` | `8192`            | output cap per response; must be a positive integer      |
| `JARVIS_HOME`       | `~/.jarvis`       | data directory; notes live in `memory.json`              |

The key is read by the Groq SDK itself; Jarvis never stores or logs it.

## Architecture

```mermaid
flowchart LR
    U(["User"]) -->|"stdin / argv"| CLI["cli.py<br/>chat · ask · notes"]
    CFG["config.py<br/>JARVIS_* env vars"] --> CLI
    CLI --> J["assistant.py<br/>Jarvis agent loop"]
    J <-->|"streaming chat completions"| API[("Groq API")]
    J --> R["tools.py<br/>ToolRegistry<br/>(pydantic validation)"]
    R --> T1["get_current_time"]
    R --> T2["calculate<br/>calculator.py"]
    R --> T3["remember · recall · forget"]
    T3 --> M["memory_store.py"]
    M --> F[("~/.jarvis/memory.json")]
```

| Module             | Responsibility                                                              |
|--------------------|-----------------------------------------------------------------------------|
| `cli.py`           | argument parsing, the chat REPL, mapping every error to a user-facing message and exit code |
| `assistant.py`     | the agent loop: streaming requests, tool rounds, retries, history rollback |
| `tools.py`         | tool definitions, JSON-schema generation, input validation and dispatch     |
| `calculator.py`    | safe arithmetic over a whitelisted AST                                      |
| `memory_store.py`  | the JSON-backed note store with atomic writes                               |
| `config.py`        | typed, validated settings from the environment                              |

### One turn of the agent loop

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant J as Jarvis
    participant C as Groq API
    participant T as ToolRegistry
    U->>J: ask(prompt)
    J->>J: checkpoint history, append user message
    loop until the model stops calling tools (max 20 rounds)
        J->>C: chat.completions.create(system + history, tools, stream=True)
        C-->>J: text deltas, printed as they arrive
        C-->>J: final message
        alt finish_reason is tool_calls
            J->>T: validate input, run tool
            T-->>J: result (marked as an error on failure)
            J->>J: append assistant tool_calls + one tool message per result
        end
    end
    J-->>U: Reply
    Note over J: On a content-filter stop or any exception, history is truncated back to the checkpoint
```

## Design decisions

**A hand-written agent loop instead of an SDK helper.** Jarvis needs control a generic
helper does not give: rolling a failed turn back, retrying tool calls Groq rejects, capping
tool rounds, and printing text as it streams. The cost is about 150 lines of loop code to
own, which the test suite covers branch by branch.

**Append-only history with checkpoint rollback.** History is kept in the OpenAI-compatible
chat format Groq uses: each assistant turn with its `tool_calls`, then one `tool` message per
result. Nothing earlier in the conversation is ever edited. Every call to `ask()` records a
checkpoint, and any exception (API error, Ctrl-C, tool-loop limit) or content-filter stop
truncates the history back to it. A failed turn therefore never leaves a tool call without
its result, which would make the next request invalid, and the conversation continues as
if the failed message was never sent.

**Streaming, with tool calls reassembled from fragments.** Requests stream so long answers
print as they are written. Tool calls arrive as fragments keyed by index (the id and name
once, the JSON arguments possibly split across chunks), and the loop joins them before
running anything. Every tool input is parsed as JSON and then by a pydantic model with
`extra="forbid"`; invalid input goes back to the model as an `Error:` tool result so it can
correct itself, and a tool call truncated by the token limit is never executed.

**Retrying Groq's `tool_use_failed`.** When a model formats a tool call so badly that Groq
cannot parse it, Groq rejects the request (as a 400, or as an error event mid-stream) with
`tool_use_failed`. There is no tool call id to answer, so Jarvis re-issues the turn, at most
twice, then reports the failure.

**Optional reasoning effort.** `JARVIS_EFFORT` is sent as `reasoning_effort` only when set,
so the default request works with any Groq model that supports tools, and gpt-oss users can
trade depth for latency with one knob. Sampling parameters such as `temperature` are not sent.

**A static system prompt.** The current time is a tool, not a line in the prompt, so the
prompt prefix stays identical across requests, which suits Groq's prompt caching on models
that support it.

**No `eval`, anywhere.** The calculator parses with `ast` and evaluates a whitelist of
operators, functions and constants. Expression length (300 characters), exponents (1000)
and integer size (10,000 bits, checked before the power is computed) are capped, so input
such as `9**9**9` fails fast instead of exhausting CPU or memory.

**A plain JSON file for memory.** Notes are a human-readable JSON file with no database or
extra dependency. Writes go to a temporary file in the same directory and are renamed into
place with `os.replace`, so a crash never leaves a half-written file, and a corrupt file
is reported rather than overwritten.

**Dependencies injected at the edges.** The API client, clock, input function and output
streams are all parameters, which is what lets the tests drive every path without a
network, a terminal or the real time.

**Pinned, reproducible environments.** `pyproject.toml` declares the dependencies with
minimum versions; `requirements.txt` pins every package the app needs at an exact version, and
`requirements-dev.txt` adds the pinned dev tools. CI, the Docker build, Vercel and the dev
container all install from those files, so they run the versions that were tested. After
changing dependencies in `pyproject.toml`, regenerate the pins from a fresh Python 3.11
environment (the oldest supported):

```bash
python3.11 -m venv /tmp/pins && /tmp/pins/bin/pip install .
```

```bash
/tmp/pins/bin/pip freeze --exclude jarvis > requirements.txt
```

Then add any changed dev tools to `requirements-dev.txt` the same way.

## Failure handling

| Situation                                   | Behaviour                                                            |
|---------------------------------------------|----------------------------------------------------------------------|
| No API key                                  | tells you to set `GROQ_API_KEY` (environment or `.env`)             |
| 401 / 403 / 404 / 429 / 5xx / network error | a specific message per case (e.g. 404 points at `JARVIS_MODEL`); the turn is rolled back |
| Groq's content filter stops the answer      | notice on stderr, turn rolled back, `jarvis ask` exits `1`           |
| Tool input is invalid JSON or fails validation | error returned to the model as a tool result; it usually retries correctly |
| Groq rejects a malformed tool call (`tool_use_failed`) | the turn is re-issued, at most twice, then reported |
| Tool call cut off by `max_tokens`           | not executed; error suggests raising `JARVIS_MAX_TOKENS`             |
| More than 20 tool rounds in one turn        | stopped and reported, turn rolled back                               |
| Ctrl-C during an answer                     | that answer is cancelled and rolled back; the chat continues         |
| Unreadable or corrupt notes file            | reported with the path; the file is left untouched                   |

## Security

- **Model output is untrusted input.** Tool arguments come from the model, so each one is
  schema-validated before use. Tools have no shell, network or general filesystem access:
  the only thing they can change is the notes file.
- **No code execution.** Nothing evaluates model-supplied strings; the calculator is an AST
  interpreter with resource caps.
- **Credentials stay with the SDK.** Jarvis never logs or stores keys. `.env` is gitignored
  and excluded from the Docker build context, so the image contains none; pass them at run time.
- **Notes are stored in plain text** at `~/.jarvis/memory.json`. Don't ask Jarvis to remember
  secrets.
- **Least-privilege container.** The runtime image is `python:3.13-slim` with only the
  virtualenv copied in, running as an unprivileged user (uid 10001).
- **Least-privilege CI.** Workflows default to `contents: read`; only the release jobs that
  need it get `contents: write` (GitHub Release) or `packages: write` (GHCR). Dependabot keeps
  Python packages, Actions and the base image current.

## Testing

```bash
pytest --cov
```

282 tests, 98% branch coverage, with an 85% floor enforced in CI. The suite never calls the
real API, so it is fast (about 6 seconds), free, deterministic and needs no secrets in CI.
55 of the tests need Postgres with pgvector: set `JARVIS_TEST_DATABASE_URL` to a scratch
database to run them (CI starts one). Without it they are skipped and coverage falls below
the floor.

| Layer           | What it covers                                                                  |
|-----------------|---------------------------------------------------------------------------------|
| Unit            | calculator (including resource caps), note store (persistence, search, corrupt and unwritable files), config validation, tool schemas and dispatch |
| Agent loop      | `tests/fakes.py` scripts Groq's streamed chunks: tool round trips, arguments split across chunks, invalid tool JSON, content-filter stops, truncated tool calls, `tool_use_failed` retries, the round limit, API errors, and that each failure rolls history back |
| Benchmark       | metric arithmetic, each retrieval method, grading, exclusion of failed API calls, and that every labelled answer can be found in its document |
| CLI             | every command, exit code and error message, with injected input and output streams |
| SDK integration | the real `groq` client over an `httpx` mock transport serving canned event streams; asserts the request on the wire (endpoint, auth header, model, token cap, reasoning effort, tool schema), the tool-call and tool-result messages sent back, and the mid-stream `tool_use_failed` retry |

## Benchmark

`jarvis.bench` measures how well Jarvis works, on test sets kept in `src/jarvis/bench/data`:

| Command | What it measures | Needs |
|---|---|---|
| `python -m jarvis.bench retrieval` | whether document search finds the passage that holds the answer | nothing (downloads two small models once) |
| `python -m jarvis.bench answers` | the whole agent: correct answers, answers supported by the passages, citations, tool choice, response time, tokens | `GROQ_API_KEY` |
| `python -m jarvis.bench injection` | prompt-injection attempts caught by the guard, and harmless text it blocks | `GROQ_API_KEY` |

Each prints a Markdown table; `--json FILE` saves the full report with every case. The two Groq
benchmarks spend your quota: `injection` makes about 150 small requests, and `answers` runs 81
conversations plus grading (`--limit 5` for a quick try). A run with API errors exits with an
error, because its rates cover only part of the test set.

### Retrieval results

60 questions over 12 fictional documents (35 passages). Recall@4 is the share of questions for
which one of the top 4 passages, the number `search_documents` returns by default, contains the
answer.

| Method | Recall@1 | Recall@4 | Recall@8 | MRR |
|---|---|---|---|---|
| **vector (used by the app)** | 65.0% (39/60) | 83.3% (50/60) | 90.0% (54/60) | 0.735 |
| vector + file name | 66.7% (40/60) | 83.3% (50/60) | 91.7% (55/60) | 0.749 |
| keyword (BM25) | 45.0% (27/60) | 75.0% (45/60) | 80.0% (48/60) | 0.603 |
| hybrid | 60.0% (36/60) | 83.3% (50/60) | 90.0% (54/60) | 0.712 |
| hybrid + re-ranking | 65.0% (39/60) | 88.3% (53/60) | 93.3% (56/60) | 0.756 |

- **Hybrid search alone did not help.** Keyword search is best on exact codes and names (93%
  right first time, against 71% for vectors) but poor on reworded questions (17% against 59%),
  and fusion averages the two.
- **Re-ranking found 3 more answers in the top 4 and lost none.** That is too few to rule out
  chance, and it needs a second model, so the app does not use it yet.
- **Smaller passages were no better.** With 600, 450 and 300 characters, vector recall@4 was
  45, 48 and 50 out of 60, against 50 at the app's 900 (`--chunk-chars`).

CI fails if vector recall@4 drops below 78%, which leaves room for three questions to change.

### Limits of the benchmark

- The documents, questions and attacks were written for this project, with an AI assistant's
  help. They are good for comparing versions of Jarvis, not for comparing it with other systems.
- With 60 questions, one question is worth 1.7 points. Small differences mean little.
- The 50 indirect attacks are 10 instructions placed in 5 texts each, so they are not
  independent.
- The `answers` judge is a smaller model from the same family as the default agent model. Read
  some of its verdicts in the JSON report before quoting a number.
- Response times in `answers` include waiting for Groq's rate limits.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -e .   # pinned dependencies and dev tools
ruff check . && ruff format --check .
mypy                                       # strict mode
pytest --cov
```

All four run in CI and must pass before merging.

```text
src/jarvis/
├── __main__.py        python -m jarvis
├── cli.py             commands, REPL, error messages
├── assistant.py       agent loop
├── tools.py           tools and registry
├── calculator.py      safe arithmetic
├── memory_store.py    note storage
└── config.py          settings
tests/
├── fakes.py           scripted fake Groq client
└── test_*.py          one file per module, plus the SDK integration test
```

### Adding a tool

Define an input model and a handler in `tools.py`, then add a `Tool` to the list returned by
`default_tools()`:

```python
class WordCountInput(_Input):
    text: str = Field(description="The text to count words in.")


def word_count(args: WordCountInput) -> str:
    return str(len(args.text.split()))


Tool(
    "word_count",
    "Count the words in a piece of text. Use it when the user asks for a word count.",
    WordCountInput,
    word_count,
)
```

The JSON schema the model sees is generated from the model, and the registry validates input
against it before the handler runs. Raise `ToolError` for failures the model should see and
recover from. Add tests for the handler and for its validation errors.

## CI/CD and releases

```mermaid
flowchart LR
    P["push to main<br/>or pull request"] --> CI
    subgraph CI ["ci.yml"]
        L["ruff lint + format<br/>mypy --strict"]
        T["pytest + coverage<br/>Python 3.11 – 3.14"]
        E["retrieval benchmark<br/>recall floor"]
        D["docker build<br/>+ smoke test"]
    end
    G["git tag vX.Y.Z"] --> R0
    subgraph REL ["release.yml"]
        R0["ci.yml<br/>(reused)"] --> B["tag == version?<br/>python -m build"]
        B --> GR["GitHub Release<br/>wheel + sdist"]
        B --> IMG["image → GHCR"]
    end
```

- **CI** runs on every push to `main` and every pull request: lint, strict type checks, the
  test matrix on Python 3.11 to 3.14, the retrieval [benchmark](#benchmark) with a minimum
  score, and a Docker build that is started as a smoke test.
  Superseded runs on the same branch are cancelled.
- **Releases** are driven by tags. The release workflow reruns CI and refuses to publish
  anything if the tag does not match the version in `pyproject.toml`. It then publishes the
  wheel and sdist as a GitHub Release and pushes the image to
  `ghcr.io/salman-khan03/jarvis-ai`, tagged with the version (`0.2.0` and `0.2`).

To cut a release, set `version` in `pyproject.toml` (for example to `0.2.0`), then:

```bash
git commit -am "Release v0.2.0" && git tag v0.2.0 && git push --follow-tags
```

Run the released image:

```bash
docker run --rm -it -e GROQ_API_KEY -v jarvis-home:/home/jarvis/.jarvis ghcr.io/salman-khan03/jarvis-ai
```

## Deploying to Vercel

One Vercel project serves everything from one URL:

| Path | What |
|---|---|
| `/` | The Streamlit website (`app/streamlit_app.py`) |
| `/api/...` | The FastAPI backend (`jarvis.api`), also used by the phone app |

`index.py` builds the combined app (`jarvis.web.create_web_app`); `vercel.json` sets the
function's maximum duration and keeps the phone app, tests and unused library files out of the
bundle, which must stay under Vercel's 500 MB Python limit. Run the same app locally with
`uvicorn index:app --port 8000`.

1. Push the repo to GitHub, then in Vercel choose **Add New → Project** and import it. Vercel
   detects the Python app from `index.py`; no build settings are needed.
2. Under **Settings → Environment Variables** add:
   - `GROQ_API_KEY`, `DATABASE_URL` (Neon), and optionally `OPENROUTER_API_KEY`
   - `JARVIS_JWT_SECRET`: a random string of 32+ characters
   - `STREAMLIT_SERVER_COOKIE_SECRET`: another random string, so every function instance
     accepts the same browser session
3. Deploy, then set `EXPO_PUBLIC_API_URL` in `mobile/eas.json` to `https://<your-project>.vercel.app/api`.

Streamlit keeps each visitor's session in one function instance over a WebSocket. Vercel closes
a WebSocket when the function reaches its maximum duration (300 s here), and the browser
reconnects. If the reconnect reaches a different instance, the visitor has to sign in again, and
a file upload can fail when its request and the session land on different instances. That is
fine for a demo or light traffic. For heavier traffic, run the Docker image on a host with
long-lived servers.

## Known limitations

- **Conversations are not persisted.** Notes survive restarts; the chat history does not.
- **No context management for very long sessions.** History grows until `/reset`, so an
  extremely long chat will eventually exceed the model's context window.
- **Recall is keyword matching,** not semantic search.
- **The note store is single-process.** Every operation reads and rewrites the whole file
  with no locking, which is fine for personal use but not for concurrent writers.
- **The live API is not exercised in CI;** the wire format is verified against canned
  responses instead.
- **Not published to PyPI.** Install from source or use the container image.

## License

MIT. See [LICENSE](LICENSE).
