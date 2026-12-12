from pathlib import Path

import pytest

from jarvis.config import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, ConfigError, Settings


def test_defaults() -> None:
    settings = Settings.from_env({})
    assert settings.model == DEFAULT_MODEL == "claude-opus-5-5"
    assert settings.effort == "medium"
    assert settings.max_tokens == DEFAULT_MAX_TOKENS
    assert settings.memory_path == Path.home() / ".jarvis" / "memory.json"


def test_overrides(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "JARVIS_MODEL": "claude-sonnet-5-5",
            "JARVIS_EFFORT": " HIGH ",
            "JARVIS_MAX_TOKENS": "32000",
            "JARVIS_HOME": str(tmp_path),
        }
    )
    assert settings.model == "claude-sonnet-5-5"
    assert settings.effort == "high"
    assert settings.max_tokens == 32000
    assert settings.memory_path == tmp_path / "memory.json"


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"JARVIS_EFFORT": "extreme"}, "JARVIS_EFFORT"),
        ({"JARVIS_MAX_TOKENS": "lots"}, "must be an integer"),
        ({"JARVIS_MAX_TOKENS": "0"}, "must be positive"),
    ],
)
def test_invalid_values(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)


def test_database_url() -> None:
    url = "postgresql://jarvis:s3cret@ep-x.neon.tech/neondb?sslmode=require"
    settings = Settings.from_env({"JARVIS_DATABASE_URL": f"  {url}  "})
    assert settings.database_url == url
    assert "s3cret" not in repr(settings)
    assert Settings.from_env({"JARVIS_DATABASE_URL": " "}).database_url is None


def test_database_url_must_be_postgres() -> None:
    with pytest.raises(ConfigError, match="JARVIS_DATABASE_URL") as caught:
        Settings.from_env({"JARVIS_DATABASE_URL": "mysql://u:s3cret@host/db"})
    assert "s3cret" not in str(caught.value)


def test_pinecone_settings() -> None:
    settings = Settings.from_env(
        {
            "PINECONE_API_KEY": " pk-secret ",
            "JARVIS_PINECONE_INDEX": "my-docs-2",
            "JARVIS_PINECONE_NAMESPACE": "salman",
        }
    )
    assert settings.pinecone_api_key == "pk-secret"
    assert settings.pinecone_index == "my-docs-2"
    assert settings.pinecone_namespace == "salman"
    assert "pk-secret" not in repr(settings)
    defaults = Settings.from_env({})
    assert defaults.pinecone_api_key is None
    assert (defaults.pinecone_index, defaults.pinecone_namespace) == ("jarvis-docs", "default")


@pytest.mark.parametrize("name", ["My_Docs", "-docs", "docs-", "a" * 46])
def test_pinecone_index_name_is_validated(name: str) -> None:
    with pytest.raises(ConfigError, match="JARVIS_PINECONE_INDEX"):
        Settings.from_env({"JARVIS_PINECONE_INDEX": name})


def test_mcp_servers_are_parsed() -> None:
    raw = (
        '[{"name": "github", "url": "https://mcp.example.com/mcp",'
        ' "authorization_token": "gh-secret", "allowed_tools": ["search_issues"]},'
        ' {"name": "docs", "url": "https://docs.example.com/mcp"}]'
    )
    settings = Settings.from_env({"JARVIS_MCP_SERVERS": raw})
    github, docs = settings.mcp_servers
    assert github.to_param() == {
        "type": "url",
        "name": "github",
        "url": "https://mcp.example.com/mcp",
        "authorization_token": "gh-secret",
        "tool_configuration": {"allowed_tools": ["search_issues"]},
    }
    assert docs.to_param() == {"type": "url", "name": "docs", "url": "https://docs.example.com/mcp"}
    assert "gh-secret" not in repr(settings) and "gh-secret" not in repr(github)
    assert Settings.from_env({}).mcp_servers == ()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("not json", "JSON list"),
        ('{"name": "x"}', "JSON list"),
        ('["x"]', "must be an object"),
        ('[{"name": "a", "url": "https://a", "token": "s3cret"}]', "unknown keys: token"),
        ('[{"name": "bad name", "url": "https://a"}]', "needs a name"),
        ('[{"url": "https://a"}]', "needs a name"),
        ('[{"name": "a", "url": "https://a"}, {"name": "a", "url": "https://b"}]', "used twice"),
        ('[{"name": "a", "url": "http://localhost:3000"}]', "https:// url"),
        ('[{"name": "a", "url": "https://a", "authorization_token": 5}]', "must be a string"),
        ('[{"name": "a", "url": "https://a", "allowed_tools": "search"}]', "list of tool names"),
    ],
)
def test_mcp_servers_are_validated(raw: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message) as exc:
        Settings.from_env({"JARVIS_MCP_SERVERS": raw})
    assert "s3cret" not in str(exc.value)
