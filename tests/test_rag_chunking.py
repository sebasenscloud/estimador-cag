"""Pipeline de embeddings (Sesión 7, paso 2). Sin llamadas reales a OpenAI."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import embeddings as embeddings_api
from app.config import settings
from app.generation.rag.chunking.base import Chunker, count_tokens
from app.generation.rag.chunking.structural import (
    JSONStructuralChunker,
    render_component_text,
    serialize_budget,
)
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.schemas import Budget
from app.main import app

client = TestClient(app)
SAMPLE = Path(__file__).resolve().parent.parent / "data/budgets_sample.json"
RAW = json.loads(SAMPLE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def budgets():
    return [Budget.model_validate(raw) for raw in RAW]


class FakeEmbeddings:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3]) for _ in kwargs["input"]]
        )


# --- schemas y chunker ---------------------------------------------------------


def test_sample_budgets_validate(budgets):
    assert len(budgets) == 17
    assert all(b.components for b in budgets)


def test_unknown_sector_fails_loudly():
    raw = {
        **RAW[0],
        "client_metadata": {**RAW[0]["client_metadata"], "sector": "fintech"},
    }

    with pytest.raises(ValidationError):
        Budget.model_validate(raw)


def test_structural_chunker_gives_one_chunk_per_component(budgets):
    chunks = JSONStructuralChunker().chunk(budgets)

    assert len(chunks) == sum(len(b.components) for b in budgets)
    assert (
        chunks[0].chunk_id
        == f"{budgets[0].budget_id}::{budgets[0].components[0].component_id}"
    )
    assert isinstance(JSONStructuralChunker(), Chunker)


def test_every_chunk_carries_its_parent_context(budgets):
    budget = budgets[0]
    text = render_component_text(budget, budget.components[0])

    assert text.startswith(f"[Project: {budget.project_summary}]")
    assert f"Client sector: {budget.client_metadata.sector}" in text
    assert budget.client_metadata.name not in text  # el nombre del cliente no se embebe


def test_metadata_travels_but_is_not_embedded(budgets):
    chunk = JSONStructuralChunker().chunk(budgets[:1])[0]

    assert chunk.metadata["budget_id"] == budgets[0].budget_id
    assert chunk.metadata["estimated_hours"] == budgets[0].components[0].estimated_hours
    assert chunk.token_count == count_tokens(chunk.text) > 0


def test_serialize_budget_contains_every_component(budgets):
    text = serialize_budget(budgets[0])

    assert all(f"Component: {c.name}" in text for c in budgets[0].components)


# --- endpoint ----------------------------------------------------------------------


def test_ingest_returns_vectors_and_stats(budgets):
    fake = FakeEmbeddings()
    app.dependency_overrides[embeddings_api.get_embedder] = lambda: OpenAIEmbedder(
        client=SimpleNamespace(embeddings=fake)
    )
    try:
        response = client.post("/api/v1/embeddings/ingest", json={"budgets": RAW[:2]})
    finally:
        app.dependency_overrides.clear()

    body = response.json()
    n = sum(len(b.components) for b in budgets[:2])
    assert response.status_code == 200
    assert body["stats"]["total_chunks"] == len(body["chunks"]) == n
    assert body["chunks"][0]["embedding"] == [0.1, 0.2, 0.3]
    assert body["stats"]["estimated_cost_usd"] > 0
    assert fake.calls == 1  # un solo lote


def test_ingest_without_openai_key_is_503(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", None)

    response = client.post("/api/v1/embeddings/ingest", json={"budgets": RAW[:1]})

    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]


def test_ingest_rejects_an_empty_list():
    app.dependency_overrides[embeddings_api.get_embedder] = lambda: OpenAIEmbedder(
        client=SimpleNamespace(embeddings=FakeEmbeddings())
    )
    try:
        response = client.post("/api/v1/embeddings/ingest", json={"budgets": []})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
