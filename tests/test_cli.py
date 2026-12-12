import io
import sys
from collections.abc import Iterator
from pathlib import Path

import anthropic
import httpx2
import pytest

from jarvis import __version__
from jarvis.cli import describe_api_error, main
from jarvis.memory_store import MemoryStore
from tests.fakes import FakeClient, Turn, make_message, text_turn, tool_turn


@pytest.fixture(autouse=True)
def jarvis_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in (
        "JARVIS_MODEL",
        "JARVIS_EFFORT",
        "JARVIS_MAX_TOKENS",
        "PINECONE_API_KEY",
        "JARVIS_MCP_SERVERS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("JARVIS_HOME", str(tmp_path))
    return tmp_path


def run(
    argv: list[str], client: object = None, lines: list[str] | None = None
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    feed: Iterator[str] = iter(lines or [])

    def read_line(prompt: str) -> str:
        out.write(prompt)
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    code = main(argv, client=client, out=out, err=err, read_line=read_line)
    return code, out.getvalue(), err.getvalue()


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_ask_prints_answer(jarvis_home: Path) -> None:
    client = FakeClient([text_turn("Paris.")])
    code, out, _ = run(["ask", "Capital", "of", "France?"], client)
    assert code == 0
    assert out == "Paris.\n"
    assert client.calls[0]["messages"][0]["content"] == "Capital of France?"


def test_ask_reports_tool_activity_on_stderr(jarvis_home: Path) -> None:
    client = FakeClient([tool_turn(("tu_1", "calculate", {"expression": "2+2"})), text_turn("4.")])
    code, out, err = run(["ask", "2+2?"], client)
    assert code == 0
    assert out == "4.\n"
    assert "[tool: calculate - ok]" in err


def test_ask_refusal_exits_nonzero(jarvis_home: Path) -> None:
    client = FakeClient([Turn(make_message([], "refusal"), [])])
    code, _, err = run(["ask", "something"], client)
    assert code == 1
    assert "declined" in err


def test_notes_command(jarvis_home: Path) -> None:
    code, out, _ = run(["notes"])
    assert code == 0
    assert out == "Jarvis has no notes yet.\n"

    note = MemoryStore(jarvis_home / "memory.json").add("Birthday is 3 March")
    code, out, _ = run(["notes"])
    assert f"[{note.id}]" in out
    assert "Birthday is 3 March" in out


def test_notes_command_reports_corrupt_file(jarvis_home: Path) -> None:
    (jarvis_home / "memory.json").write_text("garbage", encoding="utf-8")
    code, _, err = run(["notes"])
    assert code == 1
    assert "could not read" in err


def test_invalid_config_exits_with_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_EFFORT", "turbo")
    code, _, err = run(["notes"])
    assert code == 2
    assert "JARVIS_EFFORT" in err


def test_chat_session(jarvis_home: Path) -> None:
    client = FakeClient([text_turn("Hello!"), text_turn("Hi again.")])
    code, out, _ = run(
        ["chat"],
        client,
        lines=["", "/help", "Hi", "/notes", "/bogus", "/reset", "Hi again", "/exit"],
    )
    assert code == 0
    assert "Commands:" in out
    assert "Hello!" in out
    assert "Jarvis has no notes yet." in out
    assert "Unknown command /bogus" in out
    assert "Started a new conversation." in out
    # After /reset the second request starts a fresh conversation.
    assert client.calls[1]["messages"] == [{"role": "user", "content": "Hi again"}]
    assert out.rstrip().endswith("Goodbye.")


def test_chat_is_default_and_ends_on_eof(jarvis_home: Path) -> None:
    code, out, _ = run([], FakeClient([]), lines=[])
    assert code == 0
    assert "online" in out
    assert out.rstrip().endswith("Goodbye.")


def test_chat_keeps_running_after_api_error(jarvis_home: Path) -> None:
    class FailingClient(FakeClient):
        def __init__(self) -> None:
            super().__init__([text_turn("Back online.")])
            self.failed = False
            original = self.messages.stream

            def stream(**kwargs: object) -> object:
                if not self.failed:
                    self.failed = True
                    raise anthropic.APIConnectionError(
                        request=httpx2.Request("POST", "https://api.anthropic.com")
                    )
                return original(**kwargs)

            self.beta.messages = type("M", (), {"stream": staticmethod(stream)})()

    code, out, err = run(["chat"], FailingClient(), lines=["Hi", "Hi again", "/quit"])
    assert code == 0
    assert "Could not reach the Claude API" in err
    assert "Back online." in out


def test_missing_credentials_message(jarvis_home: Path) -> None:
    class NoCredentials:
        class beta:
            class messages:
                @staticmethod
                def stream(**_kwargs: object) -> object:
                    raise TypeError("Could not resolve authentication method. Expected ...")

    code, _, err = run(["ask", "hi"], NoCredentials())
    assert code == 1
    assert "ant auth login" in err


def test_unrelated_type_errors_are_not_swallowed(jarvis_home: Path) -> None:
    class Broken:
        class beta:
            class messages:
                @staticmethod
                def stream(**_kwargs: object) -> object:
                    raise TypeError("a real bug")

    with pytest.raises(TypeError, match="a real bug"):
        run(["ask", "hi"], Broken())


def _status_error(cls: type[anthropic.APIStatusError], status: int) -> anthropic.APIStatusError:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request)
    return cls("boom", response=response, body=None)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_status_error(anthropic.AuthenticationError, 401), "ant auth login"),
        (_status_error(anthropic.PermissionDeniedError, 403), "not allowed"),
        (_status_error(anthropic.NotFoundError, 404), "JARVIS_MODEL"),
        (_status_error(anthropic.RateLimitError, 429), "Rate limited"),
        (_status_error(anthropic.InternalServerError, 500), "server error (500)"),
        (_status_error(anthropic.BadRequestError, 400), "(400): boom"),
        (anthropic.AnthropicError("odd"), "Claude API error: odd"),
    ],
)
def test_describe_api_error(error: anthropic.AnthropicError, expected: str) -> None:
    assert expected in describe_api_error(error)


def test_docs_add_search_and_remove(jarvis_home: Path, tmp_path: Path) -> None:
    cv = tmp_path / "cv.md"
    cv.write_text("Built a Streamlit app backed by Neon Postgres and Pinecone.", encoding="utf-8")
    code, out, _ = run(["docs", "add", str(cv)])
    assert code == 0
    assert f"Documents: local file {jarvis_home / 'documents.json'}" in out
    assert "Added cv.md (1 chunk)." in out

    code, out, _ = run(["docs", "search", "Pinecone", "app"])
    assert code == 0
    assert "[1] cv.md (score" in out
    assert "Neon Postgres" in out

    assert run(["docs", "remove", "cv.md"])[:2] == (
        0,
        f"Documents: local file {jarvis_home / 'documents.json'}\nRemoved cv.md.\n",
    )
    code, _, err = run(["docs", "remove", "cv.md"])
    assert (code, err) == (1, "No document named cv.md.\n")
    assert run(["docs", "search", "Pinecone"])[1].endswith("No matching passages.\n")


def test_docs_add_reports_unreadable_files(tmp_path: Path) -> None:
    good = tmp_path / "good.txt"
    good.write_text("fine", encoding="utf-8")
    binary = tmp_path / "photo.txt"
    binary.write_bytes(b"\xff\xfe\x00")
    code, out, err = run(["docs", "add", str(tmp_path / "missing.md"), str(binary), str(good)])
    assert code == 1
    assert "Could not add" in err and "missing.md" in err and "photo.txt" in err
    assert "Added good.txt" in out


def test_docs_reports_a_corrupt_store(jarvis_home: Path) -> None:
    (jarvis_home / "documents.json").write_text("garbage", encoding="utf-8")
    code, _, err = run(["docs", "search", "x"])
    assert code == 1
    assert "could not read documents file" in err


def test_docs_bad_pinecone_config_exits_with_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_PINECONE_INDEX", "Bad_Name")
    assert run(["docs", "search", "x"])[0] == 2


def test_chat_can_search_documents(jarvis_home: Path, tmp_path: Path) -> None:
    notes = tmp_path / "trip.md"
    notes.write_text("The flight to Lisbon leaves at 07:40 from gate B12.", encoding="utf-8")
    run(["docs", "add", str(notes)])
    client = FakeClient(
        [
            tool_turn(("t1", "search_documents", {"query": "Lisbon flight gate"})),
            text_turn("Gate B12, per trip.md."),
        ]
    )
    code, _out, err = run(["ask", "Which gate is my Lisbon flight?"], client)
    assert code == 0
    assert "[tool: search_documents - ok]" in err
    result = client.calls[1]["messages"][-1]["content"][0]
    assert "gate B12" in result["content"]


def test_mcp_command_serves_the_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    import jarvis.mcp_server

    served: list[list[str]] = []
    monkeypatch.setattr(jarvis.mcp_server, "serve", lambda registry: served.append(registry.names))
    code, out, _ = run(["mcp"])
    assert code == 0
    assert out == ""  # stdout belongs to the MCP protocol
    assert served and "search_documents" in served[0] and "remember" in served[0]


def test_mcp_command_without_the_sdk_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jarvis

    monkeypatch.setitem(sys.modules, "jarvis.mcp_server", None)
    monkeypatch.delattr(jarvis, "mcp_server", raising=False)
    code, _, err = run(["mcp"])
    assert code == 2
    assert "--extra mcp" in err


def test_chat_reports_remote_mcp_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "JARVIS_MCP_SERVERS", '[{"name": "github", "url": "https://mcp.example.com/mcp"}]'
    )
    message = make_message(
        [
            {
                "type": "mcp_tool_use",
                "id": "m1",
                "name": "search",
                "server_name": "github",
                "input": {"q": "bug"},
            },
            {
                "type": "mcp_tool_result",
                "tool_use_id": "m1",
                "is_error": True,
                "content": "rate limited",
            },
            {
                "type": "mcp_tool_use",
                "id": "m2",
                "name": "list",
                "server_name": "github",
                "input": {},
            },
            {"type": "text", "text": "GitHub is not answering."},
        ],
        "end_turn",
    )
    client = FakeClient([Turn(message, ["GitHub is not answering."])])
    code, _, err = run(["ask", "bugs?"], client)
    assert code == 0
    assert "[tool: github/search - failed]" in err
    assert "[tool: github/list - failed]" in err  # no result block came back
    assert client.calls[0]["mcp_servers"][0]["name"] == "github"
