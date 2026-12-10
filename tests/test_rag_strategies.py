"""Estrategias de chunking y comparación (Sesión 7, paso 3). Sin llamadas reales."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api import embeddings as embeddings_api
from app.config import settings
from app.foundation.llm.wrapper import LLMProviderError
from app.generation.rag.analysis.comparison import ChunkingComparator
from app.generation.rag.chunking.base import split_sentences
from app.generation.rag.chunking.strategies import (
    ALL_STRATEGIES,
    LOCAL_STRATEGIES,
    build_chunkers,
    contextual_retrieval,
    propositional,
)
from app.generation.rag.chunking.strategies.fixed_size import CHUNK_SIZE_TOKENS
from app.generation.rag.chunking.strategies.semantic import semantic_groups
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.schemas import Budget
from app.main import app
from scripts import compare_chunkers
from tests.conftest import llm_call

client = TestClient(app)
RAW = json.loads(
    (Path(__file__).resolve().parent.parent / "data/budgets_sample.json").read_text()
)
BUDGETS = [Budget.model_validate(raw) for raw in RAW]
N_COMPONENTS = sum(len(b.components) for b in BUDGETS)


class FakeEmbeddings:
    """Vector por texto: 'auth' cerca de [1, 0], el resto cerca de [0, 1]."""

    def create(self, **kwargs):
        def vector(text):
            return [1.0, 0.1] if "auth" in text.lower() else [0.1, 1.0]

        return SimpleNamespace(
            data=[SimpleNamespace(embedding=vector(t)) for t in kwargs["input"]]
        )


def fake_embedder():
    return OpenAIEmbedder(client=SimpleNamespace(embeddings=FakeEmbeddings()))


def chunks_of(name, embedder=None):
    (chunker,) = build_chunkers([name], embedder)
    return chunker, chunker.chunk(BUDGETS)


# --- estrategias locales ----------------------------------------------------------


@pytest.mark.parametrize("name", LOCAL_STRATEGIES)
def test_local_strategies_cost_nothing_and_give_unique_ids(name):
    chunker, chunks = chunks_of(name)

    assert chunks
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert (chunker.last_extra_api_calls, chunker.last_extra_cost_usd) == (0, 0.0)


def test_fixed_size_never_exceeds_its_window():
    _, chunks = chunks_of("fixed_size")

    assert max(c.token_count for c in chunks) <= CHUNK_SIZE_TOKENS
    assert len(chunks) > N_COMPONENTS  # el componente obeso se parte


def test_sentence_window_indexes_the_sentence_and_keeps_the_window():
    _, chunks = chunks_of("sentence_window")

    first = chunks[0]
    assert first.text in first.metadata["window_text"]
    assert len(first.metadata["window_text"]) >= len(first.text)


def test_hierarchical_children_point_to_their_parent():
    _, chunks = chunks_of("hierarchical")

    parents = {c.chunk_id for c in chunks if c.metadata["level"] == "parent"}
    children = [c for c in chunks if c.metadata["level"] == "child"]
    assert len(parents) == len(BUDGETS)
    assert len(children) == N_COMPONENTS
    assert {c.metadata["parent_chunk_id"] for c in children} == parents


def test_split_sentences():
    assert split_sentences("Uno. Dos? Tres!  Cuatro") == [
        "Uno.",
        "Dos?",
        "Tres!",
        "Cuatro",
    ]


# --- semantic ---------------------------------------------------------------------


def test_semantic_cuts_at_the_sharpest_topic_shift():
    sentences = ["a1", "a2", "b1", "b2"]
    vectors = [[1, 0], [1, 0.05], [0, 1], [0.05, 1]]

    assert semantic_groups(sentences, vectors) == ["a1 a2", "b1 b2"]


def test_semantic_reports_its_extra_embedding_cost():
    chunker, chunks = chunks_of("semantic", fake_embedder())

    assert chunks
    assert chunker.last_extra_api_calls == len(BUDGETS)  # un lote por presupuesto
    assert chunker.last_extra_cost_usd > 0


# --- estrategias con LLM ---------------------------------------------------------


def test_propositional_one_call_per_component(monkeypatch):
    calls = []

    def fake(system, user, model_cls, **kwargs):
        calls.append(kwargs["purpose"])
        return llm_call(
            model_cls(propositions=["Hecho uno.", "Hecho dos."]),
            "propositional_chunking",
        )

    monkeypatch.setattr(propositional, "generate_structured", fake)

    chunker, chunks = chunks_of("propositional")

    assert len(calls) == chunker.last_extra_api_calls == N_COMPONENTS
    assert len(chunks) == 2 * N_COMPONENTS
    assert chunker.last_extra_cost_usd > 0


def test_propositional_failure_keeps_the_component(monkeypatch):
    def failing(*args, **kwargs):
        raise LLMProviderError("caído")

    monkeypatch.setattr(propositional, "generate_structured", failing)

    _, chunks = chunks_of("propositional")

    assert len(chunks) == N_COMPONENTS  # un chunk por componente, nada se pierde


def test_contextual_prepends_the_generated_context_with_a_cached_document(monkeypatch):
    seen = []

    def fake(messages, **kwargs):
        seen.append(messages)
        return llm_call(
            "Este componente es del presupuesto de banca.", "contextual_chunking"
        )

    monkeypatch.setattr(contextual_retrieval, "generate_text", fake)

    chunker, chunks = chunks_of("contextual_retrieval")

    assert chunks[0].text.startswith("Este componente es del presupuesto de banca.")
    assert chunks[0].metadata["generated_context"]
    assert seen[0][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert chunker.last_extra_api_calls == N_COMPONENTS


def test_unknown_strategy_is_a_key_error():
    with pytest.raises(KeyError):
        build_chunkers(["magic"], None)


# --- comparador, endpoint y script --------------------------------------------------


def test_comparator_stats_and_top_k():
    comparator = ChunkingComparator(
        build_chunkers(["structural", "recursive"], None), fake_embedder()
    )

    stats = comparator.compute_stats(BUDGETS)
    results = comparator.run_queries(BUDGETS, ["OAuth authentication"], top_k=2)

    assert stats["structural"].n_chunks == N_COMPONENTS
    assert stats["structural"].n_obese_chunks == 1
    top = results["structural"][0].top_k
    assert len(top) == 2
    assert "auth" in top[0].text_preview.lower()


def test_comparator_without_embedder_only_refuses_queries():
    comparator = ChunkingComparator(build_chunkers(["structural"], None), None)

    assert comparator.compute_stats(BUDGETS)["structural"].n_chunks == N_COMPONENTS
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        comparator.run_queries(BUDGETS, ["x"])


def test_compare_endpoint_local_stats_work_without_a_key(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", None)

    ok = client.post(
        "/api/v1/embeddings/compare",
        json={"budgets": RAW[:3], "strategies": ["structural", "hierarchical"]},
    )
    needs_key = client.post(
        "/api/v1/embeddings/compare",
        json={"budgets": RAW[:3], "strategies": ["structural"], "queries": ["auth"]},
    )
    unknown = client.post(
        "/api/v1/embeddings/compare", json={"budgets": RAW[:3], "strategies": ["magic"]}
    )

    assert ok.status_code == 200
    assert set(ok.json()["stats_per_strategy"]) == {"structural", "hierarchical"}
    assert needs_key.status_code == 503
    assert unknown.status_code == 400


def test_compare_endpoint_with_queries():
    app.dependency_overrides[embeddings_api.get_optional_embedder] = fake_embedder
    try:
        response = client.post(
            "/api/v1/embeddings/compare",
            json={
                "budgets": RAW[:3],
                "strategies": ["structural"],
                "queries": ["auth"],
                "top_k": 1,
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert len(response.json()["queries_per_strategy"]["structural"][0]["top_k"]) == 1


def test_all_strategies_are_registered():
    assert set(ALL_STRATEGIES) == {
        "structural",
        "fixed_size",
        "recursive",
        "sentence_window",
        "hierarchical",
        "semantic",
        "propositional",
        "contextual_retrieval",
    }


def test_script_local_stats_and_report(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(settings, "openai_api_key", None)

    assert compare_chunkers.main(["--strategies", "local", "--show-stats"]) == 0
    assert "sentence_window" in capsys.readouterr().out

    monkeypatch.setattr(
        compare_chunkers, "embedder_or_none", lambda dimensions=None: fake_embedder()
    )
    report = tmp_path / "report.md"
    compare_chunkers.main(
        ["--strategies", "structural", "--queries", "auth", "--output", str(report)]
    )
    assert "## Top-k por consulta y estrategia" in report.read_text()


def test_script_refuses_queries_without_a_key(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", None)

    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        compare_chunkers.main(["--strategies", "structural", "--queries", "all"])
