"""Lógica del retriever de la Sesión 9 sin base ni OpenAI (store y embedder falsos)."""

import asyncio
from types import SimpleNamespace

import pytest

from app.generation.rag.errors import RagError, RetrievalError
from app.generation.rag.retriever import SemanticRetriever
from app.generation.rag.schemas import EstimationQuery, RetrievalFilters


def row(id_, distance, sector="ecommerce", **metadata):
    return SimpleNamespace(
        id=id_,
        document_id=1,
        chunk_type="historical_task",
        content=f"chunk {id_}",
        distance=distance,
        metadata_={"client_sector": sector, "budget_id": "TASK-1", **metadata},
    )


class FakeStore:
    def __init__(self, rows=(), candidates=10, fail=False):
        self.rows = list(rows)
        self.candidates = candidates
        self.fail = fail
        self.calls = []

    async def search_filtered(self, session, *, query_vector, top_k, filters):
        self.calls.append({"top_k": top_k, "filters": filters})
        if self.fail:
            raise ConnectionError("la base no responde")
        return self.rows[:top_k], self.candidates

    async def budget_totals(self, session, document_ids):
        self.calls.append({"totals_for": document_ids})
        return {document_id: (6, 160) for document_id in document_ids}


class FakeSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeEmbedder:
    def __init__(self, fail=False):
        self.fail = fail

    def embed_one(self, text):
        if self.fail:
            raise RuntimeError("OpenAI caído")
        return [0.1] * 1536


def retriever(store, embedder=None):
    return SemanticRetriever(
        embedder=embedder or FakeEmbedder(), session_factory=FakeSession, store=store
    )


def run(coro):
    return asyncio.run(coro)


def test_threshold_is_strict_and_applied_after_the_limit():
    store = FakeStore([row(1, 0.30), row(2, 0.45), row(3, 0.50), row(4, 0.70)])

    result = run(
        retriever(store).retrieve_vector([0.1], top_k=4, distance_threshold=0.5)
    )

    assert [chunk.id for chunk in result.chunks] == [1, 2]  # 0.50 no pasa: estricto
    assert result.discarded_by_threshold == 2
    assert result.nearest_distance == 0.30
    assert result.low_confidence is False
    assert store.calls[0]["top_k"] == 4  # la base recibe el top-k, no el umbral


def test_nothing_under_the_threshold_is_a_soft_fail():
    store = FakeStore([row(1, 0.62), row(2, 0.70)])

    result = run(retriever(store).retrieve_vector([0.1], distance_threshold=0.6))

    assert result.chunks == []
    assert result.low_confidence is True
    assert result.nearest_distance == 0.62


def test_defaults_come_from_settings(monkeypatch):
    from app.generation.rag import retriever as module

    monkeypatch.setattr(module.settings, "rag_top_k", 2)
    monkeypatch.setattr(module.settings, "rag_distance_threshold", 0.65)
    store = FakeStore([row(1, 0.1), row(2, 0.2), row(3, 0.3)])

    result = run(retriever(store).retrieve_vector([0.1]))

    assert (result.top_k, result.distance_threshold) == (2, 0.65)
    assert len(result.chunks) == 2


def test_metadata_is_flattened_for_citation():
    store = FakeStore(
        [row(7, 0.2, module="Checkout & Cart", year=2024, estimated_hours=27)]
    )

    chunk = run(retriever(store).retrieve_vector([0.1], distance_threshold=0.5)).chunks[
        0
    ]

    assert (chunk.id, chunk.sector, chunk.budget_id) == (7, "ecommerce", "TASK-1")
    assert (chunk.module, chunk.year, chunk.estimated_hours) == (
        "Checkout & Cart",
        2024,
        27,
    )


def test_store_failures_become_retrieval_errors():
    with pytest.raises(RetrievalError) as raised:
        run(retriever(FakeStore(fail=True)).retrieve_vector([0.1]))

    assert isinstance(raised.value, RagError)


def test_embedding_failures_become_retrieval_errors():
    with pytest.raises(RetrievalError):
        run(retriever(FakeStore(), FakeEmbedder(fail=True)).retrieve("checkout"))


def test_retrieve_passes_the_filters_to_the_store():
    store = FakeStore([row(1, 0.1)])
    filters = RetrievalFilters(sectors=["healthcare"], chunk_types=["historical_task"])

    run(retriever(store).retrieve("patient portal", filters=filters))

    assert store.calls[0]["filters"] == filters


def test_filters_from_the_brief_use_its_sector():
    brief = EstimationQuery(function="Online store", sector="ecommerce")

    assert RetrievalFilters.from_query(brief).sectors == ["ecommerce"]
    assert RetrievalFilters.from_query(EstimationQuery(function="x")).sectors is None
    assert RetrievalFilters.from_query(brief, ["historical_task"]).chunk_types == [
        "historical_task"
    ]
