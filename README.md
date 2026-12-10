# Jarvis

A personal AI assistant for your terminal, built on Claude. Jarvis runs on your
machine, keeps a small memory of notes between sessions, and calls local tools
(clock, calculator, notes) when a question needs them.

```text
you > remember that my passport expires in March 2029
  [tool: remember - ok]
jarvis > Noted. I'll remember that your passport expires in March 2029.

you > what's 17.5% of 2,340?
  [tool: calculate - ok]
jarvis > 17.5% of 2,340 is 409.5.
```

## Install

Jarvis needs Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/salman-khan03/Jarvis-Ai.git jarvis
```

```bash
cd jarvis && uv sync
```

## Sign in to Claude

Jarvis uses the Claude API. On your own machine, sign in with the browser (a
Claude Console account, separate from claude.ai; no API key to create):

```bash
ant auth login
```

Or set an API key from the Claude Console instead:

```bash
export ANTHROPIC_API_KEY=...
```

If you use Claude Code and it warns that its own `/login` is expiring or has
ended, run `/login` there first. Otherwise Claude Code can switch to this
sign-in without asking, which sends that conversation to the Console
organization and bills it there.

## Use

```bash
uv run jarvis                          # interactive chat (same as `jarvis chat`)
```

```bash
uv run jarvis ask "what time is it in Tokyo?"
```

```bash
uv run jarvis notes                    # list remembered notes (no API call)
```

Inside a chat:

| Command  | What it does                                      |
|----------|---------------------------------------------------|
| `/help`  | show the commands                                 |
| `/notes` | list what Jarvis remembers                        |
| `/reset` | start a new conversation (notes are kept)         |
| `/exit`  | quit (Ctrl-D and Ctrl-C also work)                |

`jarvis ask` exits with status 1 if the request failed or Claude declined it,
so it can be used in scripts.

### Tools

| Tool               | What it does                                                    |
|--------------------|-----------------------------------------------------------------|
| `get_current_time` | current date and time, in any IANA time zone                    |
| `calculate`        | exact arithmetic (`+ - * / // % **`, `sqrt`, `log`, `sin`, ...) |
| `remember`         | save a note to long-term memory                                 |
| `recall`           | search saved notes                                              |
| `forget`           | delete a note by id                                             |

Notes are stored as JSON in `~/.jarvis/memory.json`. The calculator parses
expressions itself and never calls `eval`.

### Configuration

| Variable            | Default            | Meaning                                         |
|---------------------|--------------------|-------------------------------------------------|
| `JARVIS_MODEL`      | `claude-opus-5-5`  | Claude model to use                             |
| `JARVIS_EFFORT`     | `medium`           | `low`, `medium`, `high`, `xhigh` or `max`       |
| `JARVIS_MAX_TOKENS` | `64000`            | output cap per response                         |
| `JARVIS_HOME`       | `~/.jarvis`        | where notes are stored                          |

Requests stream, use prompt caching, and opt in to server-side refusal
fallbacks: if the model declines a request, the API can retry it on a fallback
model before Jarvis reports a refusal.

## Docker

```bash
docker build -t jarvis .
```

```bash
docker run --rm -it -e ANTHROPIC_API_KEY -v jarvis-home:/home/jarvis/.jarvis jarvis
```

The image runs as a non-root user, and the volume keeps notes between runs.
Released images are published to `ghcr.io/salman-khan03/jarvis-ai`.

## Develop

```bash
uv sync
```

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest --cov
```

The tests never call the real API: they drive the agent loop with a fake
client, and one test runs the real SDK against a mocked HTTP transport.

Code lives in `src/jarvis/`:

- `assistant.py`: the agent loop (streaming, tool rounds, refusal and error rollback)
- `tools.py`: tool definitions, input validation and the registry
- `calculator.py`, `memory_store.py`: the tools' implementations
- `cli.py`, `config.py`: command line and settings

To add a tool, define a pydantic input model and a handler in `tools.py` and add
it to `default_tools()`.

## CI/CD

- **CI** (`.github/workflows/ci.yml`) runs on every push to `main` and every
  pull request: ruff, mypy (strict), pytest with coverage on Python 3.11–3.14,
  and a Docker build with a smoke test.
- **Release** (`.github/workflows/release.yml`) runs when you push a version
  tag. It reruns CI, checks the tag matches the package version, builds the
  wheel and sdist, attaches them to a GitHub Release, and pushes the image to
  GitHub Container Registry.
- **Dependabot** keeps Python dependencies, GitHub Actions and the Docker base
  image up to date.

To cut a release:

```bash
uv version --bump minor
```

```bash
git commit -am "Release v$(uv version --short)" && git tag "v$(uv version --short)" && git push --follow-tags
```

## License

MIT. See [LICENSE](LICENSE).
