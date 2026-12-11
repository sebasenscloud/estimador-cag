"""Ingesta persistente y búsqueda (Sesión 8, pasos 4 y 5) contra un Postgres real.

Usa una base aparte (estimator_test) en el Postgres de docker compose y le
aplica la migración. Si no hay Postgres (la CI), estos tests se saltean.
Embeddings falsos: nunca se llama a OpenAI.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import asyncpg
import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from alembic import command
from app.api import embeddings as embeddings_api
from app.api import search as search_api
from app.config import settings
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.ingest_service import RagIngestService
from app.generation.rag.retriever import SemanticRetriever
from app.generation.rag.store.models import ChunkRow, DocumentRow
from app.main import app
from tests.conftest import AUTH

ROOT = Path(__file__).resolve().parent.parent
RAW = json.loads((ROOT / "data/budgets_sample.json").read_text(encoding="utf-8"))
TEST_DB = "estimator_test"
client = TestClient(app, headers=AUTH)


class FakeEmbeddings:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("la API de embeddings se cayó")
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.01] * 1536) for _ in kwargs["input"]]
        )


async def _ensure_test_database(url) -> None:
    admin = await asyncpg.connect(
        user=url.username,
        password=url.password,
        host=url.host,
        port=url.port,
        database=url.database,
    )
    try:
        exists = await admin.fetchval(
            "SELECT 1 FROM pg_database WHERE datname=$1", TEST_DB
        )
        if not exists:
            await admin.execute(f'CREATE DATABASE "{TEST_DB}"')
    finally:
        await admin.close()


@pytest.fixture(scope="module")
def test_db_url():
    base = make_url(settings.database_url)
    try:
        asyncio.run(asyncio.wait_for(_ensure_test_database(base), timeout=3))
    except Exception as error:  # noqa: BLE001
        pytest.skip(
            f"Postgres no disponible ({type(error).__name__}): docker compose up -d postgres"
        )
    url = base.set(database=TEST_DB).render_as_string(hide_password=False)
    original = settings.database_url
    settings.database_url = url
    try:
        config = Config(str(ROOT / "alembic.ini"))
        config.set_main_option("script_location", str(ROOT / "alembic"))
        command.upgrade(config, "head")
    finally:
        settings.database_url = original
    return url


@pytest.fixture
def sessionmaker(test_db_url):
    # NullPool: cada uso abre su conexión, así el event loop del TestClient y
    # el de asyncio.run de los asserts no comparten conexiones.
    engine = create_async_engine(test_db_url, poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def wipe():
        async with factory() as session, session.begin():
            await session.execute(delete(DocumentRow))

    asyncio.run(wipe())
    yield factory
    asyncio.run(wipe())


def use_service(factory, embeddings):
    embedder = OpenAIEmbedder(client=SimpleNamespace(embeddings=embeddings))
    app.dependency_overrides[embeddings_api.get_ingest_service] = lambda: (
        RagIngestService(embedder=embedder, session_factory=factory)
    )


def count(factory, model) -> int:
    async def run():
        async with factory() as session:
            return (
                await session.execute(select(func.count()).select_from(model))
            ).scalar_one()

    return asyncio.run(run())


def body(i=0, path="data/budgets/bud-001.json"):
    return {
        "source_path": path,
        "document_type": "historical_budget",
        "content": RAW[i],
    }


@pytest.fixture(autouse=True)
def clear_overrides():
    yield
    app.dependency_overrides.clear()


def test_ingest_persists_the_document_and_its_chunks(sessionmaker):
    fake = FakeEmbeddings()
    use_service(sessionmaker, fake)

    response = client.post("/api/v1/embeddings/ingest", json=body())

    data = response.json()
    assert response.status_code == 200
    assert data["chunks_created"] == len(RAW[0]["components"])
    assert data["embedding_dimension"] == 1536
    assert data["ingestion_time_ms"] >= 0
    assert count(sessionmaker, DocumentRow) == 1
    assert count(sessionmaker, ChunkRow) == len(RAW[0]["components"])
    assert fake.calls == 1  # un solo lote de embeddings


def test_ingest_stamps_the_requested_chunk_type(sessionmaker):
    """El corpus por tareas (Sesión 9) se distingue por chunk_type en la columna."""
    use_service(sessionmaker, FakeEmbeddings())
    task_body = {**body(), "chunk_type": "historical_task"}

    assert client.post("/api/v1/embeddings/ingest", json=task_body).status_code == 200

    async def chunk_types():
        async with sessionmaker() as session:
            return set((await session.execute(select(ChunkRow.chunk_type))).scalars())

    assert asyncio.run(chunk_types()) == {"historical_task"}


def test_duplicate_source_path_is_409_with_the_existing_id(sessionmaker):
    use_service(sessionmaker, FakeEmbeddings())
    first = client.post("/api/v1/embeddings/ingest", json=body()).json()

    again = client.post("/api/v1/embeddings/ingest", json=body())

    assert again.status_code == 409
    assert again.json() == {
        "detail": "Document already ingested",
        "document_id": first["document_id"],
    }
    assert count(sessionmaker, DocumentRow) == 1


def test_embedder_failure_rolls_back_the_document(sessionmaker):
    """La transacción única: sin chunks no queda un documento huérfano."""
    use_service(sessionmaker, FakeEmbeddings(fail=True))

    response = client.post("/api/v1/embeddings/ingest", json=body())

    assert response.status_code == 502
    assert count(sessionmaker, DocumentRow) == 0
    assert count(sessionmaker, ChunkRow) == 0


def test_deleting_a_document_cascades_to_its_chunks(sessionmaker):
    use_service(sessionmaker, FakeEmbeddings())
    client.post("/api/v1/embeddings/ingest", json=body())
    client.post("/api/v1/embeddings/ingest", json=body(1, "data/budgets/bud-002.json"))

    async def delete_first():
        async with sessionmaker() as session, session.begin():
            await session.execute(
                delete(DocumentRow).where(
                    DocumentRow.source_path == "data/budgets/bud-001.json"
                )
            )

    asyncio.run(delete_first())

    assert count(sessionmaker, DocumentRow) == 1
    assert count(sessionmaker, ChunkRow) == len(RAW[1]["components"])


def test_ingest_without_openai_key_is_503(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", None)

    response = client.post("/api/v1/embeddings/ingest", json=body())

    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]


def test_ingest_validates_the_budget_shape():
    use_service(None, FakeEmbeddings())

    bad = client.post(
        "/api/v1/embeddings/ingest",
        json={"source_path": "x", "content": {"budget_id": "B"}},
    )

    assert bad.status_code == 422


# --- búsqueda (paso 5) ----------------------------------------------------------


class TopicEmbeddings:
    """Vector según el tema del texto: 'auth' → eje 0, 'payment' → eje 1, resto → eje 2."""

    def create(self, **kwargs):
        def vector(text):
            text = text.lower()
            axis = 0 if "auth" in text else 1 if "payment" in text else 2
            return [1.0 if i == axis else 0.001 for i in range(1536)]

        return SimpleNamespace(
            data=[SimpleNamespace(embedding=vector(t)) for t in kwargs["input"]]
        )


def ingest_corpus(factory, n=4):
    use_service(factory, TopicEmbeddings())
    for i in range(n):
        client.post(
            "/api/v1/embeddings/ingest", json=body(i, f"data/budgets/bud-{i}.json")
        )


def use_retriever(factory):
    embedder = OpenAIEmbedder(client=SimpleNamespace(embeddings=TopicEmbeddings()))
    app.dependency_overrides[search_api.get_retriever] = lambda: SemanticRetriever(
        embedder=embedder, session_factory=factory
    )


def test_search_ranks_by_cosine_distance(sessionmaker):
    ingest_corpus(sessionmaker)
    use_retriever(sessionmaker)

    response = client.post(
        "/api/v1/search", json={"query": "OAuth authentication", "k": 3}
    )

    data = response.json()
    distances = [hit["distance"] for hit in data["results"]]
    assert response.status_code == 200
    assert (data["query"], data["k"], len(data["results"])) == (
        "OAuth authentication",
        3,
        3,
    )
    assert distances == sorted(distances)  # de más cercano a más lejano
    assert "auth" in data["results"][0]["content"].lower()
    assert data["results"][0]["distance"] < 0.01
    assert data["results"][0]["chunk_type"] == "budget_component"
    assert "::" in data["results"][0]["metadata"]["chunk_id"]


def test_search_on_an_empty_corpus_is_200_without_results(sessionmaker):
    use_retriever(sessionmaker)

    response = client.post("/api/v1/search", json={"query": "anything", "k": 5})

    assert response.status_code == 200
    assert response.json()["results"] == []


@pytest.mark.parametrize("k", [0, 51])
def test_search_validates_k(k):
    use_retriever(None)

    assert client.post("/api/v1/search", json={"query": "x", "k": k}).status_code == 422


def test_search_without_openai_key_is_503(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", None)

    assert client.post("/api/v1/search", json={"query": "x"}).status_code == 503


# --- Sesión 9: POST /api/v1/retrieval/search (filtros + umbral + soft-fail) ---


def ingest_mixed_sectors(factory):
    """finance (0), ecommerce (4) y healthcare (8): 4 componentes cada uno."""
    use_service(factory, TopicEmbeddings())
    for i in (0, 4, 8):
        client.post(
            "/api/v1/embeddings/ingest", json=body(i, f"data/budgets/mixed-{i}.json")
        )


def retrieval(payload):
    return client.post("/api/v1/retrieval/search", json=payload)


def test_retrieval_threshold_keeps_only_close_chunks(sessionmaker):
    ingest_mixed_sectors(sessionmaker)
    use_retriever(sessionmaker)

    data = retrieval(
        {"query": "payment checkout", "top_k": 12, "distance_threshold": 0.5}
    ).json()

    assert data["chunks"], "hay chunks de pagos"
    assert all(chunk["distance"] < 0.5 for chunk in data["chunks"])
    assert all("payment" in chunk["content"].lower() for chunk in data["chunks"])
    assert data["discarded_by_threshold"] == 12 - len(data["chunks"])
    assert data["nearest_distance"] == data["chunks"][0]["distance"]
    assert data["low_confidence"] is False
    assert data["candidates_evaluated"] == 12


def test_retrieval_sector_filter_narrows_the_space(sessionmaker):
    ingest_mixed_sectors(sessionmaker)
    use_retriever(sessionmaker)

    data = retrieval(
        {
            "query": "payment",
            "distance_threshold": 2.0,
            "filters": {"sectors": ["ecommerce"]},
        }
    ).json()

    assert data["candidates_evaluated"] == 4
    assert {chunk["sector"] for chunk in data["chunks"]} == {"ecommerce"}
    assert {chunk["budget_id"] for chunk in data["chunks"]} == {"BUD-2024-005"}


def test_retrieval_chunk_type_and_year_filters(sessionmaker):
    ingest_mixed_sectors(sessionmaker)
    client.post(
        "/api/v1/embeddings/ingest",
        json={**body(1, "data/tasks/t-1.json"), "chunk_type": "historical_task"},
    )
    use_retriever(sessionmaker)

    tasks = retrieval(
        {
            "query": "anything",
            "distance_threshold": 2.0,
            "filters": {"chunk_types": ["historical_task"]},
        }
    ).json()
    future = retrieval(
        {"query": "anything", "distance_threshold": 2.0, "filters": {"year_min": 2025}}
    ).json()

    assert {chunk["chunk_type"] for chunk in tasks["chunks"]} == {"historical_task"}
    assert tasks["candidates_evaluated"] == len(RAW[1]["components"])
    assert future["candidates_evaluated"] == 0  # el corpus de prueba es de 2024


def test_retrieval_soft_fails_when_nothing_crosses_the_threshold(sessionmaker):
    """Ecommerce no habla de auth: el top-k existe, pero ninguno es relevante."""
    ingest_mixed_sectors(sessionmaker)
    use_retriever(sessionmaker)

    response = retrieval(
        {
            "query": "OAuth authentication",
            "distance_threshold": 0.5,
            "filters": {"sectors": ["ecommerce"]},
        }
    )

    data = response.json()
    assert response.status_code == 200  # soft-fail: no es un error
    assert data["chunks"] == []
    assert data["low_confidence"] is True
    assert data["discarded_by_threshold"] == 4
    assert data["nearest_distance"] > 0.5  # dice por cuánto no llegó


def test_retrieval_on_a_sector_without_data_is_low_confidence(sessionmaker):
    ingest_mixed_sectors(sessionmaker)
    use_retriever(sessionmaker)

    data = retrieval({"query": "x y z", "filters": {"sectors": ["industrial"]}}).json()

    assert (data["candidates_evaluated"], data["low_confidence"]) == (0, True)
    assert data["nearest_distance"] is None


def test_retrieval_uses_the_configured_defaults(sessionmaker, monkeypatch):
    monkeypatch.setattr(settings, "rag_top_k", 3)
    monkeypatch.setattr(settings, "rag_distance_threshold", 0.42)
    use_retriever(sessionmaker)

    data = retrieval({"query": "payment"}).json()

    assert (data["top_k"], data["distance_threshold"]) == (3, 0.42)


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "payment", "top_k": 0},
        {"query": "payment", "top_k": 51},
        {"query": "payment", "distance_threshold": 0},
        {"query": "payment", "filters": {"sectors": ["retail"]}},
        {"query": "x" * 2001},
    ],
)
def test_retrieval_validates_the_request(payload):
    use_retriever(None)

    assert retrieval(payload).status_code == 422


def test_retrieval_without_openai_key_is_503(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", None)

    assert retrieval({"query": "payment"}).status_code == 503


def test_retrieved_chunks_carry_their_parent_budget_totals(sessionmaker):
    ingest_mixed_sectors(sessionmaker)
    use_retriever(sessionmaker)

    data = retrieval(
        {
            "query": "payment",
            "distance_threshold": 2.0,
            "filters": {"sectors": ["ecommerce"]},
        }
    ).json()

    expected_hours = sum(c["estimated_hours"] for c in RAW[4]["components"])
    assert {chunk["budget_total_hours"] for chunk in data["chunks"]} == {expected_hours}
    assert {chunk["budget_components"] for chunk in data["chunks"]} == {4}


def test_idempotency_store_round_trip_and_ttl(sessionmaker):
    from datetime import timedelta

    from sqlalchemy import update

    from app.generation.rag.idempotency import IdempotencyRow, IdempotencyStore

    store = IdempotencyStore(sessionmaker, ttl=timedelta(hours=1))

    async def scenario():
        async with sessionmaker() as session, session.begin():
            await session.execute(delete(IdempotencyRow))
        assert await store.get("k-0001", scope="s") is None

        await store.put("k-0001", scope="s", request_hash="h1", response={"a": 1})
        # Un segundo put con la key vigente no pisa la respuesta original.
        await store.put("k-0001", scope="s", request_hash="h2", response={"a": 2})
        stored = await store.get("k-0001", scope="s")
        assert (stored.request_hash, stored.response) == ("h1", {"a": 1})
        assert await store.get("k-0001", scope="otro") is None

        # Vencida: no se devuelve y un put nuevo la reemplaza.
        async with sessionmaker() as session, session.begin():
            await session.execute(
                update(IdempotencyRow).values(
                    created_at=func.now() - timedelta(hours=2)
                )
            )
        assert await store.get("k-0001", scope="s") is None
        await store.put("k-0001", scope="s", request_hash="h3", response={"a": 3})
        assert (await store.get("k-0001", scope="s")).response == {"a": 3}

    asyncio.run(scenario())
