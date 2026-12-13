import sys
import types
from collections.abc import Iterator, Sequence

import pytest

from jarvis.embeddings import DEFAULT_EMBEDDING_MODEL, FastEmbedder


class FakeTextEmbedding:
    loads = 0

    def __init__(self, model_name: str) -> None:
        FakeTextEmbedding.loads += 1
        self.model_name = model_name
        self.dims = 384

    def embed(self, texts: Sequence[str]) -> Iterator[list[float]]:
        for _ in texts:
            yield [0.5] * self.dims


@pytest.fixture
def fake_fastembed(monkeypatch: pytest.MonkeyPatch) -> type[FakeTextEmbedding]:
    module = types.ModuleType("fastembed")
    module.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    FakeTextEmbedding.loads = 0
    return FakeTextEmbedding


def test_model_loads_once_and_embeds(fake_fastembed: type[FakeTextEmbedding]) -> None:
    embed = FastEmbedder()
    assert embed([]) == []
    assert fake_fastembed.loads == 0  # nothing to embed: the model is not even loaded
    assert embed(["a", "b"]) == [[0.5] * 384, [0.5] * 384]
    embed(["c"])
    assert fake_fastembed.loads == 1
    assert embed._model.model_name == DEFAULT_EMBEDDING_MODEL


def test_wrong_dimensions_are_rejected(fake_fastembed: type[FakeTextEmbedding]) -> None:
    embed = FastEmbedder("some/other-model")
    embed(["warm up"])
    embed._model.dims = 768
    with pytest.raises(ValueError, match="768-dimensional"):
        embed(["x"])
