"""Capa de datos como servicio (Sesión 9): API keys, rate limiting e idempotencia.

Sin LLM, embeddings ni base reales: el pipeline y el store son falsos. La
idempotencia contra Postgres real está en test_rag_pgvector.py.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import rag_estimate
from app.api.rate_limiting import limiter
from app.config import settings
from app.generation.rag.errors import GenerationError
from app.generation.rag.idempotency import StoredResponse
from app.generation.rag.pipeline import insufficient_estimate
from app.generation.rag.schemas import (
    EstimateResponse,
    EstimateTrace,
    EstimationQuery,
    RetrievalFilters,
    RetrievalTrace,
)
from app.main import app
from tests.conftest import AUTH, TEST_API_KEY

client = TestClient(app)
TRANSCRIPT = Path("examples/transcripts/02_ambiguous.txt").read_text()
ESTIMATE_URL = "/api/v1/estimate/from-transcript"
RETRIEVAL_URL = "/api/v1/retrieval/search"

RESPONSE = EstimateResponse(
    estimate=insufficient_estimate(),
    trace=EstimateTrace(
        query=EstimationQuery(function="Online store"),
        reformulation_strategy="structured",
        search_text="Online store",
        retrieval=RetrievalTrace(
            filters=RetrievalFilters(),
            candidates_evaluated=0,
            retrieved=0,
            discarded_by_threshold=0,
            nearest_distance=None,
            low_confidence=True,
        ),
        llm_calls=[],
        cost_usd=0.0,
        stages_ms={},
    ),
)


class FakeEstimator:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    async def estimate(self, transcript):
        self.calls += 1
        if self.fail:
            raise GenerationError("el LLM no respondió")
        return RESPONSE


class FakeStore:
    def __init__(self, broken=False):
        self.rows: dict[str, StoredResponse] = {}
        self.broken = broken

    async def get(self, key, *, scope):
        if self.broken:
            raise ConnectionError("la base no responde")
        return self.rows.get(key)

    async def put(self, key, *, scope, request_hash, response):
        if self.broken:
            raise ConnectionError("la base no responde")
        self.rows.setdefault(key, StoredResponse(request_hash, response))


@pytest.fixture
def service():
    estimator, store = FakeEstimator(), FakeStore()
    app.dependency_overrides[rag_estimate.get_rag_estimator] = lambda: estimator
    app.dependency_overrides[rag_estimate.get_idempotency_store] = lambda: store
    yield estimator, store
    app.dependency_overrides.clear()


def post(url=ESTIMATE_URL, headers=AUTH, transcript=TRANSCRIPT, **extra_headers):
    return client.post(
        url, json={"transcript": transcript}, headers={**headers, **extra_headers}
    )


# --- API keys --------------------------------------------------------------------


def test_missing_or_wrong_key_is_401(service):
    assert post(headers={}).status_code == 401
    response = post(headers={"X-API-Key": "otra"})
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "X-API-Key"
    assert service[0].calls == 0  # el pipeline ni se tocó


def test_valid_key_passes(service):
    assert post().status_code == 200


def test_keys_are_per_router(service, monkeypatch):
    """La key de retrieval no sirve para estimar."""
    monkeypatch.setattr(settings, "estimate_api_key", "solo-estimacion")

    assert post(headers={"X-API-Key": TEST_API_KEY}).status_code == 401
    assert post(headers={"X-API-Key": "solo-estimacion"}).status_code == 200


def test_unconfigured_key_closes_the_router(service, monkeypatch):
    monkeypatch.setattr(settings, "estimate_api_key", None)

    assert post().status_code == 503


def test_every_stage_requires_the_estimate_key():
    for stage in ("reformulate", "assemble", "generate"):
        response = client.post(f"/api/v1/estimate/stages/{stage}", json={})
        assert response.status_code == 401, stage
    assert (
        client.post(RETRIEVAL_URL, json={"query": "tienda online"}).status_code == 401
    )


def test_legacy_endpoints_stay_open():
    """Las rutas de sesiones anteriores no cambian (fuera de alcance de este paso)."""
    response = client.post("/api/v1/estimate", json={})
    assert response.status_code == 422  # valida el body, no pide key


# --- rate limiting ---------------------------------------------------------------


@pytest.fixture
def limited(monkeypatch, service):
    monkeypatch.setattr(limiter, "enabled", True)
    monkeypatch.setattr(settings, "rate_limit_estimate", "2/minute")
    limiter.reset()
    yield service
    limiter.reset()


def test_rate_limit_returns_429_with_retry_after(limited):
    assert [post().status_code for _ in range(2)] == [200, 200]

    response = post()

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "60"
    assert response.json()["limit"] == "2 per 1 minute"
    assert limited[0].calls == 2


def test_rate_limit_bucket_is_the_hashed_api_key():
    from starlette.requests import Request

    from app.api.rate_limiting import api_key_bucket

    def request(headers):
        scope = {
            "type": "http",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
            "client": ("10.0.0.1", 1234),
        }
        return Request(scope)

    a = api_key_bucket(request({"X-API-Key": "clave-a"}))
    b = api_key_bucket(request({"X-API-Key": "clave-b"}))

    assert a != b and a.startswith("key:")
    assert "clave-a" not in a  # el secreto no queda como clave del storage
    assert api_key_bucket(request({})) == "ip:10.0.0.1"


# --- idempotencia ----------------------------------------------------------------


def test_same_key_and_body_replays_without_running_the_pipeline(service):
    estimator, _ = service

    first = post(**{"Idempotency-Key": "pedido-0001"})
    second = post(**{"Idempotency-Key": "pedido-0001"})

    assert first.status_code == second.status_code == 200
    assert second.json() == first.json()
    assert second.headers["Idempotent-Replayed"] == "true"
    assert "Idempotent-Replayed" not in first.headers
    assert estimator.calls == 1


def test_same_key_with_another_body_is_409(service):
    post(**{"Idempotency-Key": "pedido-0002"})

    response = post(
        transcript=TRANSCRIPT + " Y una app móvil.",
        **{"Idempotency-Key": "pedido-0002"},
    )

    assert response.status_code == 409
    assert service[0].calls == 1


def test_without_key_every_call_runs(service):
    post()
    post()

    assert service[0].calls == 2


def test_failures_are_not_stored(service):
    estimator, store = service
    estimator.fail = True

    assert post(**{"Idempotency-Key": "pedido-0003"}).status_code == 502
    assert store.rows == {}

    estimator.fail = False
    assert post(**{"Idempotency-Key": "pedido-0003"}).status_code == 200
    assert estimator.calls == 2


def test_store_outage_fails_open(service):
    app.dependency_overrides[rag_estimate.get_idempotency_store] = lambda: FakeStore(
        broken=True
    )

    assert post(**{"Idempotency-Key": "pedido-0004"}).status_code == 200


def test_malformed_idempotency_key_is_422(service):
    assert post(**{"Idempotency-Key": "corta"}).status_code == 422
    assert post(**{"Idempotency-Key": "con espacios no vale"}).status_code == 422
