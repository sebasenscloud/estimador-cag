"""Embeddings y similitud coseno (Sesión 7, paso 1). Sin llamadas reales."""

import math
from types import SimpleNamespace

import pytest

from app.config import settings
from app.generation.rag.analysis.similarity import cosine_similarity, percentile
from app.generation.rag.embedding import embedder as embedding
from app.generation.rag.embedding.embedder import (
    BATCH_SIZE,
    MissingOpenAIKeyError,
    OpenAIEmbedder,
    estimated_cost_usd,
)
from scripts import compare


class FakeEmbeddings:
    """Devuelve un vector por texto: [largo del texto, 1.0]."""

    def __init__(self, rate_limited: int = 0):
        self.calls = []
        self.rate_limited = rate_limited

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.rate_limited:
            self.rate_limited -= 1
            raise embedding.RateLimitError(
                "lento",
                response=SimpleNamespace(request=None, status_code=429, headers={}),
                body=None,
            )
        data = [
            SimpleNamespace(embedding=[float(len(t)), 1.0]) for t in kwargs["input"]
        ]
        return SimpleNamespace(data=data)


def embedder(**kwargs):
    fake = FakeEmbeddings(**kwargs)
    return OpenAIEmbedder(client=SimpleNamespace(embeddings=fake)), fake


# --- similitud ---------------------------------------------------------------


def test_cosine_of_same_orthogonal_and_opposite_vectors():
    assert cosine_similarity([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)  # mismo ángulo
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


def test_cosine_rejects_different_dimensions():
    with pytest.raises(ValueError, match="dimensión"):
        cosine_similarity([1, 2], [1, 2, 3])


def test_percentile_interpolates():
    assert percentile([], 50) == 0.0
    assert percentile([10], 95) == 10
    assert percentile([0, 10], 50) == 5
    assert math.isclose(percentile([1, 2, 3, 4], 75), 3.25)


# --- embedder ----------------------------------------------------------------


def test_embed_texts_keeps_order_and_batches():
    emb, fake = embedder()
    texts = [f"t{i}" * (i % 3 + 1) for i in range(BATCH_SIZE + 5)]

    vectors = emb.embed_texts(texts)

    assert [v[0] for v in vectors] == [float(len(t)) for t in texts]
    assert [len(c["input"]) for c in fake.calls] == [BATCH_SIZE, 5]
    assert fake.calls[0]["model"] == "text-embedding-3-small"


def test_matryoshka_dimensions_are_sent_only_when_asked():
    emb, fake = embedder()
    emb.embed_one("hola")
    trimmed = OpenAIEmbedder(client=SimpleNamespace(embeddings=fake), dimensions=768)
    trimmed.embed_one("hola")

    assert "dimensions" not in fake.calls[0]
    assert fake.calls[1]["dimensions"] == 768


def test_rate_limit_is_retried(monkeypatch):
    monkeypatch.setattr(embedding.time, "sleep", lambda s: None)
    emb, fake = embedder(rate_limited=2)

    assert emb.embed_one("hola") == [4.0, 1.0]
    assert len(fake.calls) == 3


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", None)

    with pytest.raises(MissingOpenAIKeyError, match="OPENAI_API_KEY"):
        OpenAIEmbedder()


def test_cost_is_two_cents_per_million_tokens():
    assert estimated_cost_usd(1_000_000) == pytest.approx(0.02)


def test_compare_script_prints_the_cosine(monkeypatch, capsys):
    emb, _ = embedder()
    monkeypatch.setattr(compare, "OpenAIEmbedder", lambda dimensions=None: emb)

    assert compare.main(["--text-a", "abc", "--text-b", "abc"]) == 0
    assert "Similitud coseno: 1.0000" in capsys.readouterr().out
