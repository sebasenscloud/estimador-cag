"""Ingesta persistente (Sesión 8, paso 4) contra un Postgres real.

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
from app.config import settings
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.ingest_service import RagIngestService
from app.generation.rag.store.models import ChunkRow, DocumentRow
from app.main import app

ROOT = Path(__file__).resolve().parent.parent
RAW = json.loads((ROOT / "data/budgets_sample.json").read_text(encoding="utf-8"))
TEST_DB = "estimator_test"
client = TestClient(app)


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
