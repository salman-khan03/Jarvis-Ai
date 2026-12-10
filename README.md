# Jarvis

[![CI](https://github.com/salman-khan03/Jarvis-Ai/actions/workflows/ci.yml/badge.svg)](https://github.com/salman-khan03/Jarvis-Ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![mypy: strict](https://img.shields.io/badge/mypy-strict-2a6db2)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A personal AI assistant for the terminal, built on the Claude API. Jarvis streams its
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

The codebase is small (about 470 statements) and is built to the standard of a production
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
- [Development](#development)
- [CI/CD and releases](#cicd-and-releases)
- [Known limitations](#known-limitations)
- [License](#license)

## Quick start

Requirements: Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/salman-khan03/Jarvis-Ai.git jarvis && cd jarvis && uv sync
```

Sign in to the Claude API. The browser sign-in uses a Claude Console account (separate from
claude.ai) and needs no API key:

```bash
ant auth login
```

Or use an API key from the Claude Console:

```bash
export ANTHROPIC_API_KEY=...
```

Start a conversation:

```bash
uv run jarvis
```

> If you use Claude Code and it warns that its own `/login` is expiring or has ended, run
> `/login` there first. Otherwise Claude Code can switch to the `ant auth login` sign-in
> without asking, which sends that conversation to the Console organization and bills it.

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
| `1`  | the request failed, Claude declined it, or the notes file is unreadable |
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
| `JARVIS_MODEL`      | `claude-opus-5-5` | Claude model ID                                          |
| `JARVIS_EFFORT`     | `medium`          | `low`, `medium`, `high`, `xhigh` or `max`: depth of reasoning versus latency and cost |
| `JARVIS_MAX_TOKENS` | `64000`           | output cap per response; must be a positive integer      |
| `JARVIS_HOME`       | `~/.jarvis`       | data directory; notes live in `memory.json`              |

Credentials are read by the Anthropic SDK itself (`ant auth login` profile or
`ANTHROPIC_API_KEY`); Jarvis never stores them.

## Architecture

```mermaid
flowchart LR
    U(["User"]) -->|"stdin / argv"| CLI["cli.py<br/>chat · ask · notes"]
    CFG["config.py<br/>JARVIS_* env vars"] --> CLI
    CLI --> J["assistant.py<br/>Jarvis agent loop"]
    J <-->|"streaming Messages API"| API[("Claude API")]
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
| `assistant.py`     | the agent loop: streaming requests, tool rounds, refusal handling, history rollback |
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
    participant C as Claude API
    participant T as ToolRegistry
    U->>J: ask(prompt)
    J->>J: checkpoint history, append user message
    loop until Claude stops calling tools (max 20 rounds)
        J->>C: messages.stream(history, tools, effort, cache_control)
        C-->>J: text deltas, printed as they arrive
        C-->>J: final message
        alt stop_reason is tool_use
            J->>T: validate input, run tool
            T-->>J: tool_result (is_error on failure)
            J->>J: append assistant content + all tool results
        end
    end
    J-->>U: Reply
    Note over J: On refusal or any exception, history is truncated back to the checkpoint
```

## Design decisions

**A hand-written agent loop instead of the SDK's tool runner.** Jarvis needs control the
runner does not give: rolling a failed turn back, treating refusals as a distinct outcome,
retrying unparseable tool input, capping tool rounds, and printing text as it streams. The
cost is about 150 lines of loop code to own, which the test suite covers branch by branch.

**Append-only history with checkpoint rollback.** Each assistant message, including its
thinking blocks, is sent back to the API exactly as received; nothing earlier in the
conversation is ever edited. Every call to `ask()` records a checkpoint, and any exception
(API error, Ctrl-C, tool-loop limit) or refusal truncates the history back to it. A failed
turn therefore never leaves a dangling `tool_use` without its result, which would make the
next request invalid, and the conversation continues as if the failed message was never
sent.

**Streaming, with eager tool-input streaming and strict validation.** Requests stream so
long answers print as they are written and high `max_tokens` values never hit request
timeouts. Tools opt in to eager input streaming, so the server does not buffer tool
arguments; the trade-off is that the client owns validation. Every tool input is parsed by
a pydantic model with `extra="forbid"`, invalid input is returned to Claude as an
`is_error` tool result so it can correct itself, and a tool call truncated by `max_tokens`
is never executed.

**Effort instead of a thinking budget.** The model decides how much to think; Jarvis sets
the output effort (`JARVIS_EFFORT`, default `medium`), which trades depth for latency and
cost with one knob. Sampling parameters such as `temperature` are not sent.

**A cache-friendly prompt.** A top-level `cache_control` breakpoint caches the stable prefix
(system prompt, tool definitions and earlier turns), so each tool round re-reads the
conversation at cache prices. The system prompt is deliberately static: the current time
is a tool, not a line in the prompt, because a timestamp there would invalidate the cache
on every request.

**Server-side refusal fallback.** Requests opt in to the API's refusal fallback, so if the
model declines for policy reasons the API retries on a fallback model within the same call.
Only a refusal that survives that is reported to the user.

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

**Locked, reproducible environments.** `uv.lock` pins the full dependency graph, and CI, the
Docker build and releases all install with `uv sync --locked`, so a drifted lockfile fails
the build instead of silently changing what ships.

## Failure handling

| Situation                                   | Behaviour                                                            |
|---------------------------------------------|----------------------------------------------------------------------|
| No credentials                              | tells you to run `ant auth login` or set `ANTHROPIC_API_KEY`        |
| 401 / 403 / 404 / 429 / 5xx / network error | a specific message per case (e.g. 404 points at `JARVIS_MODEL`); the turn is rolled back |
| Claude declines (after fallback)            | notice on stderr, turn rolled back, `jarvis ask` exits `1`           |
| Tool input fails validation                 | error returned to Claude as a tool result; it usually retries correctly |
| Tool input JSON cannot be parsed            | the turn is re-issued, at most twice, then reported                 |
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
- **Credentials stay with the SDK.** Jarvis never reads, logs or stores keys. The Docker
  image contains none; pass them at run time.
- **Notes are stored in plain text** at `~/.jarvis/memory.json`. Don't ask Jarvis to remember
  secrets.
- **Least-privilege container.** The runtime image is `python:3.13-slim` with only the
  virtualenv copied in, running as an unprivileged user (uid 10001).
- **Least-privilege CI.** Workflows default to `contents: read`; only the release jobs that
  need it get `contents: write` (GitHub Release) or `packages: write` (GHCR). Dependabot keeps
  Python packages, Actions and the base image current.

## Testing

```bash
uv run pytest --cov
```

87 tests, 98% branch coverage, with an 85% floor enforced in CI. The suite never calls the
real API, so it is fast (about 3 seconds), free, deterministic and needs no secrets in CI.

| Layer           | What it covers                                                                  |
|-----------------|---------------------------------------------------------------------------------|
| Unit            | calculator (including resource caps), note store (persistence, search, corrupt and unwritable files), config validation, tool schemas and dispatch |
| Agent loop      | `tests/fakes.py` scripts Claude's responses: tool round trips, refusals, `pause_turn`, truncated tool calls, JSON retries, the round limit, API errors, and that each failure rolls history back |
| CLI             | every command, exit code and error message, with injected input and output streams |
| SDK integration | the real `anthropic` client over an `httpx` mock transport serving canned event streams; asserts the request on the wire (beta header, fallback, caching, effort, eager input streaming) and that thinking and tool blocks are sent back unchanged |

## Development

```bash
uv sync                                    # install, including dev tools
uv run ruff check . && uv run ruff format --check .
uv run mypy                                # strict mode
uv run pytest --cov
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
├── fakes.py           scripted fake Claude client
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

The JSON schema Claude sees is generated from the model, and the registry validates input
against it before the handler runs. Raise `ToolError` for failures Claude should see and
recover from. Add tests for the handler and for its validation errors.

## CI/CD and releases

```mermaid
flowchart LR
    P["push to main<br/>or pull request"] --> CI
    subgraph CI ["ci.yml"]
        L["ruff lint + format<br/>mypy --strict"]
        T["pytest + coverage<br/>Python 3.11 – 3.14"]
        D["docker build<br/>+ smoke test"]
    end
    G["git tag vX.Y.Z"] --> R0
    subgraph REL ["release.yml"]
        R0["ci.yml<br/>(reused)"] --> B["tag == version?<br/>uv build"]
        B --> GR["GitHub Release<br/>wheel + sdist"]
        B --> IMG["image → GHCR"]
    end
```

- **CI** runs on every push to `main` and every pull request: lint, strict type checks, the
  test matrix on Python 3.11 to 3.14, and a Docker build that is started as a smoke test.
  Superseded runs on the same branch are cancelled.
- **Releases** are driven by tags. The release workflow reruns CI and refuses to publish
  anything if the tag does not match the version in `pyproject.toml`. It then publishes the
  wheel and sdist as a GitHub Release and pushes the image to
  `ghcr.io/salman-khan03/jarvis-ai`, tagged with the version (`0.2.0` and `0.2`).

To cut a release:

```bash
uv version --bump minor
```

```bash
git commit -am "Release v$(uv version --short)" && git tag "v$(uv version --short)" && git push --follow-tags
```

Run the released image:

```bash
docker run --rm -it -e ANTHROPIC_API_KEY -v jarvis-home:/home/jarvis/.jarvis ghcr.io/salman-khan03/jarvis-ai
```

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
