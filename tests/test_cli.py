import io
from collections.abc import Iterator
from pathlib import Path

import groq
import httpx
import pytest

from jarvis import __version__
from jarvis.cli import describe_api_error, entry, main, use_utf8
from jarvis.memory_store import MemoryStore
from tests.fakes import FakeClient, text_turn, tool_turn


@pytest.fixture(autouse=True)
def jarvis_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("JARVIS_MODEL", "JARVIS_EFFORT", "JARVIS_MAX_TOKENS"):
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
    assert client.calls[0]["messages"][1]["content"] == "Capital of France?"


def test_ask_reports_tool_activity_on_stderr(jarvis_home: Path) -> None:
    client = FakeClient([tool_turn(("tu_1", "calculate", {"expression": "2+2"})), text_turn("4.")])
    code, out, err = run(["ask", "2+2?"], client)
    assert code == 0
    assert out == "4.\n"
    assert "[tool: calculate - ok]" in err


def test_ask_refusal_exits_nonzero(jarvis_home: Path) -> None:
    client = FakeClient([text_turn("", finish_reason="content_filter")])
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
    assert client.calls[1]["messages"][1:] == [{"role": "user", "content": "Hi again"}]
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
            original = self.completions.create

            def create(**kwargs: object) -> object:
                if not self.failed:
                    self.failed = True
                    raise groq.APIConnectionError(
                        request=httpx.Request("POST", "https://api.groq.com")
                    )
                return original(**kwargs)

            self.chat.completions = type("C", (), {"create": staticmethod(create)})()

    code, out, err = run(["chat"], FailingClient(), lines=["Hi", "Hi again", "/quit"])
    assert code == 0
    assert "Could not reach the Groq API" in err
    assert "Back online." in out


def test_missing_api_key_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    code, _, err = run(["ask", "hi"])  # no injected client: the real SDK is built
    assert code == 1
    assert "GROQ_API_KEY" in err


def test_entry_loads_dotenv_without_overriding_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "from-dotenv"
    project = tmp_path / "project"
    (project / "sub").mkdir(parents=True)
    (project / ".env").write_text(f"JARVIS_HOME={home}\nJARVIS_MAX_TOKENS=lots\n", encoding="utf-8")
    monkeypatch.chdir(project / "sub")  # found by searching upward
    monkeypatch.delenv("JARVIS_HOME")
    monkeypatch.setenv("JARVIS_MAX_TOKENS", "100")  # already set: the file must not win

    assert entry(["notes"]) == 0
    assert "no notes yet" in capsys.readouterr().out
    import os

    assert os.environ["JARVIS_HOME"] == str(home)
    assert os.environ["JARVIS_MAX_TOKENS"] == "100"


def test_entry_prefers_env_local_over_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    local, shared = tmp_path / "from-local", tmp_path / "from-env"
    (tmp_path / ".env").write_text(f"JARVIS_HOME={shared}\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text(f"JARVIS_HOME={local}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("JARVIS_HOME")

    assert entry(["notes"]) == 0
    capsys.readouterr()
    import os

    assert os.environ["JARVIS_HOME"] == str(local)


def _status_error(cls: type[groq.APIStatusError], status: int) -> groq.APIStatusError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return cls("boom", response=response, body=None)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_status_error(groq.AuthenticationError, 401), "GROQ_API_KEY"),
        (_status_error(groq.PermissionDeniedError, 403), "not allowed"),
        (_status_error(groq.NotFoundError, 404), "JARVIS_MODEL"),
        (_status_error(groq.RateLimitError, 429), "Rate limited"),
        (_status_error(groq.InternalServerError, 500), "server error (500)"),
        (_status_error(groq.BadRequestError, 400), "(400): boom"),
        (groq.GroqError("odd"), "Groq API error: odd"),
    ],
)
def test_describe_api_error(error: groq.GroqError, expected: str) -> None:
    assert expected in describe_api_error(error)


def test_use_utf8_lets_a_legacy_code_page_stream_print_any_character() -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    with pytest.raises(UnicodeEncodeError):
        stream.write("12\u202f%")
        stream.flush()
    use_utf8(stream)
    stream.write("12\u202f%")
    stream.flush()
    assert raw.getvalue().endswith("12\u202f%".encode())
    use_utf8(io.StringIO())  # not a byte stream: left alone
