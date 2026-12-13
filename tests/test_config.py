from pathlib import Path

import pytest

from jarvis.config import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, ConfigError, Settings


def test_defaults() -> None:
    settings = Settings.from_env({})
    assert settings.model == DEFAULT_MODEL == "openai/gpt-oss-120b"
    assert settings.effort is None
    assert settings.max_tokens == DEFAULT_MAX_TOKENS
    assert settings.memory_path == Path.home() / ".jarvis" / "memory.json"


def test_overrides(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "JARVIS_MODEL": "qwen/qwen3.8-27b",
            "JARVIS_EFFORT": " HIGH ",
            "JARVIS_MAX_TOKENS": "32000",
            "JARVIS_HOME": str(tmp_path),
        }
    )
    assert settings.model == "qwen/qwen3.8-27b"
    assert settings.effort == "high"
    assert settings.max_tokens == 32000
    assert settings.memory_path == tmp_path / "memory.json"


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"JARVIS_EFFORT": "extreme"}, "JARVIS_EFFORT"),
        ({"JARVIS_EFFORT": "max"}, "JARVIS_EFFORT"),
        ({"JARVIS_MAX_TOKENS": "lots"}, "must be an integer"),
        ({"JARVIS_MAX_TOKENS": "0"}, "must be positive"),
    ],
)
def test_invalid_values(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)
