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
