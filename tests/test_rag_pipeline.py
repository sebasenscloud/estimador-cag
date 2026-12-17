"""Orquestador RAG y endpoints de la Sesión 9 (sin LLM, embeddings ni base reales)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import rag_estimate
from app.generation.rag import generator, pipeline
from app.generation.rag.pipeline import RagEstimator
from app.generation.rag.query_reformulator import Reformulation
from app.generation.rag.schemas import (
    Estimate,
    EstimationQuery,
    RetrievalFilters,
    RetrievalResult,
    RetrievedChunk,
    TaskItem,
    WorkModule,
)
from app.main import app
from tests.conftest import AUTH, llm_call

client = TestClient(app, headers=AUTH)
TRANSCRIPT = Path("examples/transcripts/02_ambiguous.txt").read_text()
QUERY = EstimationQuery(function="Online store", sector="ecommerce")


def chunk(id_, distance=0.4):
    return RetrievedChunk(
        id=id_,
        document_id=1,
        chunk_type="historical_task",
        content=f"Component: task {id_}",
        distance=distance,
        budget_id="TASK-1",
        metadata={},
    )


def retrieval(chunks):
    return RetrievalResult(
        chunks=chunks,
        low_confidence=not chunks,
        top_k=10,
        distance_threshold=0.6,
        filters=RetrievalFilters(sectors=["ecommerce"]),
        candidates_evaluated=40,
        discarded_by_threshold=10 - len(chunks),
        nearest_distance=chunks[0].distance if chunks else 0.81,
        search_time_ms=5,
    )


ESTIMATE = Estimate(
    total_engineer_days=99,  # el modelo se equivoca: las tareas suman 8
    modules=[
        WorkModule(
            name="Checkout",
            tasks=[
                TaskItem(name="Carrito", engineer_days=5, sources=[1]),
                TaskItem(name="Pago", engineer_days=3, sources=[2]),
            ],
        )
    ],
    confidence="medium",
    reasoning="De las fuentes 1 y 2.",
)


class FakeRetriever:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def retrieve(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return self.result


@pytest.fixture
def fake_llm(monkeypatch):
    """Reformulación y generación falsas; registra cuántas generaciones hubo."""
    generations = []

    def reformulate(transcript):
        return Reformulation(
            query=QUERY,
            strategy="structured",
            metrics=llm_call(QUERY, purpose="query_reformulation").metrics,
        )

    def generate(system, user, response_model, **kwargs):
        generations.append(user)
        return llm_call(ESTIMATE, purpose=kwargs["purpose"])

    monkeypatch.setattr(pipeline, "reformulate_query", reformulate)
    monkeypatch.setattr(rag_estimate, "reformulate_query", reformulate)
    monkeypatch.setattr(generator, "generate_structured", generate)
    return generations


def run_pipeline(result):
    import asyncio

    fake = FakeRetriever(result)
    return asyncio.run(RagEstimator(fake).estimate(TRANSCRIPT)), fake


# --- orquestador ---------------------------------------------------------------


def test_pipeline_produces_a_validated_estimate_with_its_trace(fake_llm):
    response, fake = run_pipeline(retrieval([chunk(1), chunk(2)]))

    assert response.estimate.total_engineer_days == 8  # reconciliado en código
    trace = response.trace
    assert trace.declared_total == 99
    assert trace.query == QUERY and trace.reformulation_strategy == "structured"
    assert trace.retrieval.retrieved == 2 and trace.context.source_ids == [1, 2]
    assert [call.purpose for call in trace.llm_calls] == [
        "query_reformulation",
        "rag_generation",
    ]
    assert trace.cost_usd == pytest.approx(0.009)
    assert set(trace.stages_ms) == {
        "guardrail",
        "reformulation",
        "retrieval",
        "assembly",
        "generation",
    }
    # El retrieval usa el texto compuesto y los filtros del brief.
    assert fake.calls[0]["query"] == trace.search_text
    assert fake.calls[0]["filters"].sectors == ["ecommerce"]


def test_soft_fail_returns_insufficient_without_calling_the_generator(fake_llm):
    response, _ = run_pipeline(retrieval([]))

    assert fake_llm == []  # ni una llamada de generación
    assert response.estimate.confidence == "insufficient"
    assert response.estimate.total_engineer_days is None
    assert response.trace.retrieval.low_confidence
    assert response.trace.context is None
    assert len(response.trace.llm_calls) == 1


# --- endpoints -------------------------------------------------------------------


@pytest.fixture
def api(fake_llm):
    def install(result):
        app.dependency_overrides[rag_estimate.get_rag_estimator] = lambda: RagEstimator(
            FakeRetriever(result)
        )

    yield install
    app.dependency_overrides.clear()


def test_from_transcript_endpoint(api):
    api(retrieval([chunk(1), chunk(2)]))

    response = client.post(
        "/api/v1/estimate/from-transcript", json={"transcript": TRANSCRIPT}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["estimate"]["total_engineer_days"] == 8
    assert body["trace"]["context"]["source_ids"] == [1, 2]


def test_from_transcript_rejects_short_transcripts(api):
    api(retrieval([]))

    response = client.post(
        "/api/v1/estimate/from-transcript", json={"transcript": "muy corto"}
    )

    assert response.status_code == 422


def test_guardrail_blocks_personal_data(api):
    api(retrieval([]))
    transcript = TRANSCRIPT + "\nEscribime a ana.perez@example.com"

    response = client.post(
        "/api/v1/estimate/from-transcript", json={"transcript": transcript}
    )

    assert response.status_code == 400


def test_pipeline_failures_are_502(api, monkeypatch):
    from app.generation.rag.errors import ReformulationError

    def broken(transcript):
        raise ReformulationError("sin brief")

    monkeypatch.setattr(pipeline, "reformulate_query", broken)
    api(retrieval([]))

    response = client.post(
        "/api/v1/estimate/from-transcript", json={"transcript": TRANSCRIPT}
    )

    assert response.status_code == 502
    assert "ReformulationError" in response.json()["detail"]


def test_stage_reformulate(fake_llm):
    response = client.post(
        "/api/v1/estimate/stages/reformulate", json={"transcript": TRANSCRIPT}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["query"]["sector"] == "ecommerce"
    assert body["search_text"].startswith("Online store")


def test_stage_assemble_truncates_by_whole_chunks():
    chunks = [chunk(i, 0.1 * i).model_dump() for i in range(1, 30)]

    response = client.post(
        "/api/v1/estimate/stages/assemble", json={"chunks": chunks, "max_tokens": 256}
    )

    body = response.json()
    assert response.status_code == 200
    assert body["source_ids"] and body["dropped_ids"]
    assert body["tokens"] <= 256
    assert body["context"].count("<source ") == len(body["source_ids"])


def test_stage_generate_reassembles_and_validates(fake_llm):
    response = client.post(
        "/api/v1/estimate/stages/generate",
        json={
            "query": QUERY.model_dump(),
            "chunks": [chunk(1).model_dump(), chunk(2).model_dump()],
        },
    )

    body = response.json()
    assert response.status_code == 200
    assert body["estimate"]["total_engineer_days"] == 8
    assert body["declared_total"] == 99
    assert body["context"]["source_ids"] == [1, 2]
    assert '<source id="1"' in fake_llm[0]
