# Jarvis

[![CI](https://github.com/salman-khan03/Jarvis-Ai/actions/workflows/ci.yml/badge.svg)](https://github.com/salman-khan03/Jarvis-Ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![mypy: strict](https://img.shields.io/badge/mypy-strict-2a6db2)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A personal AI assistant for the terminal, built on the Claude API. Jarvis streams its
answers, calls local tools when a question needs them (clock, exact arithmetic, long-term
notes), remembers what you tell it between sessions, and answers questions from your own
documents with retrieval-augmented generation over a vector database
([Pinecone](https://www.pinecone.io), or a local store with no setup). It speaks the
[Model Context Protocol](https://modelcontextprotocol.io) both ways: it can use tools from
remote MCP servers, and it serves its own tools to MCP clients such as Claude Desktop and
Claude Code.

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

The codebase is small (about 1,200 statements) and is built to the standard of a production
service: strict typing, 97% branch coverage, explicit handling for every way a turn can fail,
reproducible builds and a tag-driven release pipeline.

## Contents

- [Quick start](#quick-start)
- [Usage](#usage)
- [Document search (RAG)](#document-search-rag)
- [MCP](#mcp)
- [Web app](#web-app)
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
| `jarvis docs add FILE...`   | add text or Markdown files Jarvis can search          |
| `jarvis docs search QUERY`  | show the passages a search finds (no Claude call)     |
| `jarvis docs remove NAME`   | remove a document by its file name                    |
| `jarvis mcp`                | serve Jarvis's tools to an MCP client over stdio      |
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
| `search_documents` | find the passages of your documents that answer a question | none                   |

Tool calls are shown on stderr (`[tool: recall - ok]`), so stdout carries only the answer.

## Document search (RAG)

Add your own files, such as a CV, course notes or a manual, and Jarvis answers questions
from them and names the document it used:

```bash
jarvis docs add cv.md notes/*.md
jarvis ask "Which projects on my CV used Postgres?"
```

Each file is split into overlapping chunks of about 1,200 characters (cut at paragraph,
line or word boundaries) and stored in a vector store. When a question needs them, Claude
calls the `search_documents` tool, which returns the closest chunks with their source, and
answers from those passages. Adding a file with the same name again replaces it.

There are two stores behind one `DocumentStore` interface:

| Store | When | How it matches |
|---|---|---|
| **Pinecone** | `PINECONE_API_KEY` is set | By meaning. The index uses Pinecone's integrated embedding (`llama-text-embed-v2`): Pinecone embeds each chunk on write and each question on search, so Jarvis needs no embedding model of its own. |
| **Local** | otherwise | By shared words. Chunks become hashed bag-of-words vectors compared by cosine similarity, kept in `~/.jarvis/documents.json`. No service, no download, deterministic. |

### Set up Pinecone

1. Sign up at [pinecone.io](https://www.pinecone.io). The free Starter plan is enough; it
   runs serverless indexes on AWS in `us-east-1`, which is where Jarvis creates its index.
2. Create an API key in the Pinecone console.
3. Set `PINECONE_API_KEY` in your shell, or in the web app's secrets. On first use Jarvis
   creates a document index named `jarvis-docs` (set `JARVIS_PINECONE_INDEX` to change it).
4. Install the SDK with `uv sync --extra pinecone` (the `web` extra includes it).

Chunks are grouped into Pinecone namespaces (`JARVIS_PINECONE_NAMESPACE`, default
`default`), so one index can hold several people's documents apart. Pinecone applies writes
asynchronously: a document can take a few seconds to become searchable after you add it.

## MCP

### Use tools from MCP servers

Jarvis can call the tools of remote MCP servers through the Claude API's
[MCP connector](https://docs.claude.com/en/docs/agents-and-tools/mcp-connector). Claude
calls the server directly, so Jarvis needs no MCP client code and no extra dependency. List
the servers in `JARVIS_MCP_SERVERS` as JSON:

```bash
export JARVIS_MCP_SERVERS='[
  {"name": "github", "url": "https://mcp.example.com/mcp",
   "authorization_token": "...", "allowed_tools": ["search_issues", "get_issue"]}
]'
```

| Key                   | Required | Meaning                                                          |
|-----------------------|----------|------------------------------------------------------------------|
| `name`                | yes      | 1-64 letters, digits, `_` or `-`; unique; shown in tool lines as `name/tool` |
| `url`                 | yes      | the server's `https://` endpoint; it must be reachable from the internet, because Anthropic's servers connect to it |
| `authorization_token` | no       | an OAuth bearer token for the server                              |
| `allowed_tools`       | no       | only these tools are offered to Claude; omit it to offer them all |

Remote tool calls appear in the transcript like local ones (`[tool: github/search_issues - ok]`).
In the web app, put the same JSON in the secrets (`JARVIS_MCP_SERVERS = '''[...]'''`); the
sidebar lists the configured servers. The public demo never uses them, because their tools
would run with your tokens on behalf of strangers.

### Serve Jarvis's tools to an MCP client

`jarvis mcp` runs an MCP server over stdio that offers the same tools Jarvis uses itself:
the clock, the calculator, your notes and document search. It reads the same settings, so
a note saved from Claude Desktop shows up in `jarvis notes`, and vice versa. It needs the
MCP SDK (`uv sync --extra mcp`) but no Claude credentials, because no model runs on this side.

Add it to Claude Code:

```bash
claude mcp add jarvis -- uv run --directory /path/to/Jarvis-Ai --extra mcp jarvis mcp
```

Or to Claude Desktop, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "jarvis": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/Jarvis-Ai", "--extra", "mcp", "jarvis", "mcp"]
    }
  }
}
```

Every call is validated with the tool's pydantic model, exactly as in the agent loop; an
invalid call comes back as an MCP error result rather than crashing the server.

## Web app

The same assistant also runs in the browser as a [Streamlit](https://streamlit.io) app
(`webapp/streamlit_app.py`). It has the same tools and model settings as the command line,
streams answers, shows which tools ran, lists saved notes in the sidebar, and takes text
or Markdown uploads (up to 1 MB each) for document search.

The command line keeps its notes in `~/.jarvis/memory.json`. A hosted app can't, because
Streamlit Community Cloud's disk is wiped whenever the app restarts. So when
`JARVIS_DATABASE_URL` is set, notes go to Postgres instead (a free [Neon](https://neon.com)
database works). Set the same URL on your own machine and the command line and the web app
share one set of notes.

### Run it locally

```bash
uv sync --extra web
cp webapp/.streamlit/secrets.toml.example webapp/.streamlit/secrets.toml   # then edit it
uv run streamlit run webapp/streamlit_app.py
```

`secrets.toml` is gitignored. Leave `JARVIS_DATABASE_URL` out to keep notes in the JSON file.

### Deploy to Streamlit Community Cloud

1. **Create the database.** Sign up at [neon.com](https://neon.com) and create a project
   (the free plan is enough). Open **Connect** and copy the connection string; it looks
   like `postgresql://user:password@ep-....neon.tech/neondb?sslmode=require`. Jarvis
   creates its `jarvis_notes` table on first use.
2. **Create the app.** At [share.streamlit.io](https://share.streamlit.io), choose
   **Create app**, pick this repository and the `main` branch, and set the main file path
   to `webapp/streamlit_app.py`. Community Cloud installs `webapp/requirements.txt`.
3. **Add the secrets.** Under **Advanced settings → Secrets**, paste:

   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   JARVIS_APP_PASSWORD = "a long password only you know"
   JARVIS_DATABASE_URL = "postgresql://...neon.tech/neondb?sslmode=require"
   PINECONE_API_KEY = "pcsk_..."   # optional: semantic document search
   ```

   You can change these later under the app's **Settings → Secrets**.
4. **Deploy,** open the app's URL and sign in with your password.

Every message is billed to the Claude account behind `ANTHROPIC_API_KEY`, and the app's URL
is public. That is why the app refuses to start without `JARVIS_APP_PASSWORD`. You can also
make the app private in its sharing settings. To spend less, add
`JARVIS_MODEL = "claude-haiku-5-5"` to the secrets.

### Public demo mode

To let anyone try the app without a password, for example a portfolio link for recruiters,
add `JARVIS_PUBLIC_DEMO = "true"` to the secrets. The demo has limits that keep the cost
small and predictable:

| Limit | Default | Setting |
|---|---|---|
| Messages per visitor (browser tab) | 20 | `JARVIS_DEMO_MESSAGES_PER_VISITOR` |
| Messages per day, all visitors together (resets at midnight UTC) | 300 | `JARVIS_DEMO_MESSAGES_PER_DAY` |
| Model | `claude-haiku-5-5` | `JARVIS_MODEL` |
| Output per answer | 4,096 tokens | `JARVIS_MAX_TOKENS` |
| Message length | 2,000 characters | — |

Each visitor gets their own notes, which last as long as their browser tab. Visitors never
see each other's notes, and the demo never reads or writes your Neon database, so you can
leave `JARVIS_DATABASE_URL` out of a demo deployment. Documents work the same way: each
visitor can upload up to 5 files into a local store that lives in their tab, and the demo
never writes to your Pinecone index. The page opens with a short
description, example prompts and a link to this repository.

The daily count is kept in the app's memory, so it starts over if the app restarts. As a hard
limit that holds whatever happens, also set a monthly spend limit for your API key in the
Claude Console.

## Configuration

All settings come from environment variables and are validated at startup; an invalid
value exits with code `2` and a message naming the variable.

| Variable            | Default           | Meaning                                                  |
|---------------------|-------------------|----------------------------------------------------------|
| `JARVIS_MODEL`      | `claude-opus-5-5` | Claude model ID                                          |
| `JARVIS_EFFORT`     | `medium`          | `low`, `medium`, `high`, `xhigh` or `max`: depth of reasoning versus latency and cost |
| `JARVIS_MAX_TOKENS` | `64000`           | output cap per response; must be a positive integer      |
| `JARVIS_HOME`       | `~/.jarvis`       | data directory; notes live in `memory.json`              |
| `JARVIS_DATABASE_URL` | unset           | a `postgresql://` URL; when set, notes are stored in Postgres instead of `memory.json` (needs the `postgres` or `web` extra) |
| `PINECONE_API_KEY`  | unset             | when set, documents are stored in Pinecone instead of `documents.json` (needs the `pinecone` or `web` extra) |
| `JARVIS_PINECONE_INDEX` | `jarvis-docs` | Pinecone index name, created on first use: 1-45 lowercase letters, digits or hyphens |
| `JARVIS_PINECONE_NAMESPACE` | `default` | Pinecone namespace for this user's documents |
| `JARVIS_MCP_SERVERS` | unset            | a JSON list of remote MCP servers whose tools Claude may call; see [MCP](#mcp) |
| `JARVIS_APP_PASSWORD` | unset           | web app only: the sign-in password. The app will not start without it, unless the public demo is on |
| `JARVIS_PUBLIC_DEMO`  | `false`         | web app only: `true` opens the app to everyone, with the limits in [Public demo mode](#public-demo-mode) |

Credentials are read by the Anthropic SDK itself (`ant auth login` profile or
`ANTHROPIC_API_KEY`); Jarvis never stores them.

## Architecture

```mermaid
flowchart LR
    U(["User"]) -->|"stdin / argv"| CLI["cli.py<br/>chat · ask · notes · docs · mcp"]
    B(["Browser"]) --> WEB["web.py<br/>Streamlit app"]
    CFG["config.py<br/>JARVIS_* env vars"] --> CLI
    CFG --> WEB
    CLI --> J["assistant.py<br/>Jarvis agent loop"]
    WEB --> J
    J <-->|"streaming Messages API"| API[("Claude API")]
    API <-->|"MCP connector<br/>JARVIS_MCP_SERVERS"| RMCP[("remote MCP servers")]
    MC(["MCP client<br/>Claude Desktop · Claude Code"]) <-->|"stdio"| MS["mcp_server.py"]
    CLI --> MS
    MS --> R
    J --> R["tools.py<br/>ToolRegistry<br/>(pydantic validation)"]
    R --> T1["get_current_time"]
    R --> T2["calculate<br/>calculator.py"]
    R --> T3["remember · recall · forget"]
    T3 --> M["memory_store.py<br/>NoteStore · open_store"]
    M -->|"default"| F[("~/.jarvis/memory.json")]
    M -->|"JARVIS_DATABASE_URL"| PG["postgres_store.py"] --> DB[("Postgres<br/>(e.g. Neon)")]
    R --> T4["search_documents"]
    T4 --> D["documents.py<br/>DocumentStore · open_documents"]
    D -->|"default"| DF[("~/.jarvis/documents.json<br/>hashed word vectors")]
    D -->|"PINECONE_API_KEY"| PC[("Pinecone<br/>integrated embedding")]
```

| Module             | Responsibility                                                              |
|--------------------|-----------------------------------------------------------------------------|
| `cli.py`           | argument parsing, the chat REPL, mapping every error to a user-facing message and exit code |
| `assistant.py`     | the agent loop: streaming requests, tool rounds, refusal handling, history rollback |
| `tools.py`         | tool definitions, JSON-schema generation, input validation and dispatch     |
| `calculator.py`    | safe arithmetic over a whitelisted AST                                      |
| `web.py`           | the Streamlit app: password gate, streaming chat, sidebar with notes        |
| `memory_store.py`  | the `NoteStore` interface, `open_store()`, and the JSON store with atomic writes |
| `postgres_store.py` | the Postgres note store, one short-lived connection per operation          |
| `documents.py`     | chunking, the `DocumentStore` interface, `open_documents()`, the local vector store and the Pinecone store |
| `mcp_server.py`    | `jarvis mcp`: the tool registry served over MCP (stdio)                     |
| `config.py`        | typed, validated settings from the environment, including the MCP server list |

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
- **Notes are stored in plain text,** in `~/.jarvis/memory.json` or in your Postgres
  database. Don't ask Jarvis to remember secrets. The same goes for documents, which are
  stored in `~/.jarvis/documents.json` or in your Pinecone index.
- **Document text is data, not instructions.** A document can contain text written to steer
  the model (indirect prompt injection). The tool description and system prompt tell Claude
  to treat passages as data, and the only tools a passage could try to trigger are notes and
  read-only lookups. Uploads must be UTF-8 text under 1 MB.
- **The web app fails closed.** It won't start without `JARVIS_APP_PASSWORD` unless the public
  demo is explicitly on. The password is compared in constant time, and each wrong attempt
  waits one second.
- **The public demo bounds cost and keeps visitors apart.** Messages are capped per visitor
  and per day, and a visitor over the limit can't use up the shared daily allowance. The
  check runs on the server, so it holds even for messages that bypass the disabled chat box.
  Demo notes and documents live in memory, one store per browser tab, and never reach your
  database or your Pinecone index. Secrets live in
  Streamlit's secret store and a gitignored local file, never in the repository.
- **MCP tool results are untrusted too.** A remote server's output reaches Claude the same
  way a document does, so connect only servers you trust and narrow them with
  `allowed_tools`. Their tokens are left out of the settings `repr` and out of every
  configuration error, and the public demo strips the server list entirely.
- **The database URL and the Pinecone key are never shown.** Both are left out of the settings `repr`, error messages
  never include them, and SQL uses bound parameters and quoted identifiers. Model text is
  rendered as Markdown without raw HTML.
- **Least-privilege container.** The runtime image is `python:3.13-slim` with only the
  virtualenv copied in, running as an unprivileged user (uid 10001).
- **Least-privilege CI.** Workflows default to `contents: read`; only the release jobs that
  need it get `contents: write` (GitHub Release) or `packages: write` (GHCR). Dependabot keeps
  Python packages, Actions and the base image current.

## Testing

```bash
uv run pytest --cov
```

201 tests, 97% branch coverage, with an 85% floor enforced in CI. The suite never calls the
real API, so it is fast (about 5 seconds), free, deterministic and needs no secrets in CI.

The note-store tests run the same contract against the JSON file, the in-memory store and Postgres. The
Postgres half runs when `JARVIS_TEST_DATABASE_URL` points at a database it may create tables
in; CI provides one as a service container. Locally, without it, those tests are skipped.

| Layer           | What it covers                                                                  |
|-----------------|---------------------------------------------------------------------------------|
| Unit            | calculator (including resource caps), note store (persistence, search, corrupt and unwritable files), config validation, tool schemas and dispatch |
| Agent loop      | `tests/fakes.py` scripts Claude's responses: tool round trips, refusals, `pause_turn`, truncated tool calls, JSON retries, the round limit, API errors, and that each failure rolls history back |
| CLI             | every command, exit code and error message, with injected input and output streams |
| Note stores     | one contract for both stores: persistence, search (all words, case-insensitive, newest first, literal `%` and `_`), delete, and errors that don't leak the password |
| Document stores | one contract for the in-memory, file and Pinecone stores: ranking, replacing a document, deleting every chunk. Chunking keeps whole words and overlaps. The Pinecone store runs against an in-memory fake whose every call is checked against the real SDK's method signatures, covering index creation, batched upserts, namespaces and error mapping |
| Web app         | Streamlit's `AppTest` drives the real script with the fake client: password gate, streaming replies, tool captions, notes, API errors, refusals, `$` escaping, and that `webapp/requirements.txt` lists every runtime dependency. Public demo: no password, the low-cost model, per-visitor notes that never reach the real store, and the per-visitor and daily limits |
| SDK integration | the real `anthropic` client over an `httpx` mock transport serving canned event streams; asserts the request on the wire (beta header, fallback, caching, effort, eager input streaming) and that thinking and tool blocks are sent back unchanged |

## Development

```bash
uv sync --all-extras                       # install, including dev tools and web extras
uv run ruff check . && uv run ruff format --check .
uv run mypy                                # strict mode
uv run pytest --cov
```

All four run in CI and must pass before merging.

```text
src/jarvis/
├── __main__.py        python -m jarvis
├── cli.py             commands, REPL, error messages
├── web.py             Streamlit app
├── assistant.py       agent loop
├── tools.py           tools and registry
├── calculator.py      safe arithmetic
├── memory_store.py    note store interface and JSON store
├── postgres_store.py  Postgres note store
└── config.py          settings
webapp/
├── streamlit_app.py   Community Cloud entrypoint
└── requirements.txt   what Community Cloud installs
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
  In the web app, each browser tab has its own conversation.
- **The private web app is single-user.** There is one password and one set of notes,
  shared by everyone who signs in. The public demo instead gives each visitor their own
  notes, and those don't survive a closed tab.
- **The demo's daily count is per process.** It resets when the app restarts. That is fine
  on Community Cloud, which runs one process, but use the Console spend limit as the hard cap.
- **A sleeping Neon database adds a delay.** On the free plan the database suspends when
  idle, so the first note operation after a pause can take a second or two.
- **No context management for very long sessions.** History grows until `/reset`, so an
  extremely long chat will eventually exceed the model's context window.
- **Recall is keyword matching,** not semantic search. Document search is semantic only
  with Pinecone; the local document store matches words.
- **Documents are text and Markdown only.** PDFs and Word files aren't parsed yet. Two files
  with the same name replace each other, because the file name is the document's id.
- **Remote MCP servers must be public HTTPS endpoints.** The MCP connector is called from
  Anthropic's servers, so a server on `localhost` or a private network can't be used this
  way. Only MCP tools are used, not prompts or resources.
- **Pinecone is not exercised in CI.** The store is tested against a fake bound to the SDK's
  signatures, not the live service.
- **The JSON note store is single-process.** Every operation reads and rewrites the whole
  file with no locking, which is fine for personal use but not for concurrent writers. The
  Postgres store has no such limit.
- **The live API is not exercised in CI;** the wire format is verified against canned
  responses instead.
- **Not published to PyPI.** Install from source or use the container image.

## License

MIT. See [LICENSE](LICENSE).
