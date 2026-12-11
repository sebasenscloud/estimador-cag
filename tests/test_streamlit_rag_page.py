"""Página Streamlit de la Sesión 9 (AppTest, con la API simulada)."""

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

PAGE = Path(__file__).parent.parent / "pages" / "1_RAG_desde_transcripcion.py"

ESTIMATE = {
    "total_engineer_days": 8,
    "duration_weeks": 3,
    "modules": [
        {
            "name": "Checkout",
            "description": None,
            "tasks": [
                {
                    "name": "Carrito",
                    "description": None,
                    "engineer_days": 5,
                    "sources": [1],
                },
                {
                    "name": "Emails",
                    "description": None,
                    "engineer_days": 3,
                    "sources": [],
                },
            ],
        }
    ],
    "sources": [{"source_id": 1, "relevance": "primary", "used_for": "carrito"}],
    "assumptions": [
        {"description": "Emails sin antecedente", "impact": "low", "rationale": "x"}
    ],
    "confidence": "medium",
    "reasoning": "De la fuente 1.",
    "insufficient_context_explanation": None,
}
TRACE = {
    "query": {"function": "Online store", "sector": "ecommerce"},
    "reformulation_strategy": "structured",
    "search_text": "Online store. For the ecommerce sector.",
    "retrieval": {
        "filters": {},
        "candidates_evaluated": 40,
        "retrieved": 2,
        "discarded_by_threshold": 8,
        "nearest_distance": 0.45,
        "low_confidence": False,
    },
    "context": None,
    "llm_calls": [{}, {}],
    "cost_usd": 0.02,
    "declared_total": 9,
    "stages_ms": {"reformulation": 2000, "generation": 25000},
}
CHUNK = {
    "id": 1,
    "document_id": 1,
    "chunk_type": "historical_task",
    "content": "Carrito",
    "distance": 0.45,
    "budget_id": "TASK-1",
    "module": "Checkout",
    "estimated_hours": 40,
    "metadata": {},
}


class FakeApi:
    def __init__(self, status=200, low_confidence=False, replayed=False):
        self.status = status
        self.low_confidence = low_confidence
        self.replayed = replayed
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        path = url.split("/api/v1")[1]
        self.calls.append((path, headers))
        request = httpx.Request("POST", url)
        if self.status != 200:
            return httpx.Response(self.status, json={"detail": "no"}, request=request)
        bodies = {
            "/estimate/from-transcript": {"estimate": ESTIMATE, "trace": TRACE},
            "/estimate/stages/reformulate": {
                "query": TRACE["query"],
                "strategy": "structured",
                "search_text": TRACE["search_text"],
                "llm_call": {},
            },
            "/retrieval/search": {
                "chunks": [] if self.low_confidence else [CHUNK],
                "low_confidence": self.low_confidence,
                "nearest_distance": 0.8 if self.low_confidence else 0.45,
            },
            "/estimate/stages/assemble": {
                "context": "<budget/>",
                "source_ids": [1],
                "dropped_ids": [],
                "budgets": 1,
                "tokens": 120,
            },
            "/estimate/stages/generate": {"estimate": ESTIMATE},
        }
        extra = {"Idempotent-Replayed": "true"} if self.replayed else {}
        return httpx.Response(200, json=bodies[path], headers=extra, request=request)


@pytest.fixture
def page(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "estimate_api_key", "clave-estimacion")
    monkeypatch.setattr(settings, "retrieval_api_key", "clave-retrieval")

    def start(api):
        monkeypatch.setattr(httpx, "post", api.post)
        app = AppTest.from_file(str(PAGE), default_timeout=30)
        app.run()
        app.selectbox[0].select("02_ambiguous").run()
        return app

    return start


def markdown(app) -> str:
    return "\n".join(element.value for element in app.markdown)


def test_complete_mode_renders_the_estimate_and_its_trace(page):
    api = FakeApi()
    app = page(api)

    app.button[0].click().run()

    assert [path for path, _ in api.calls] == ["/estimate/from-transcript"]
    sent = api.calls[0][1]
    assert sent["X-API-Key"] == "clave-estimacion"
    assert sent["Idempotency-Key"].startswith("st-")
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Días de ingeniería"] == "8"
    assert metrics["Llamadas al LLM"] == "2"
    assert "Emails sin antecedente" in markdown(app)
    assert "declaró 9 d" in app.caption[-1].value


def test_api_keys_are_never_rendered(page):
    app = page(FakeApi())
    app.button[0].click().run()

    rendered = str([element.value for element in app.main if hasattr(element, "value")])
    assert "clave-estimacion" not in rendered and "clave-retrieval" not in rendered


def test_replayed_result_is_flagged(page):
    app = page(FakeApi(replayed=True))

    app.button[0].click().run()

    assert "no se volvió a llamar al LLM" in app.success[0].value


def test_unauthorized_shows_a_hint(page):
    app = page(FakeApi(status=401))

    app.button[0].click().run()

    assert "ESTIMATE_API_KEY" in app.error[0].value


def test_step_by_step_runs_every_stage_with_the_right_key(page):
    api = FakeApi()
    app = page(api)
    app.radio[0].set_value("Paso a paso").run()

    app.button[0].click().run()

    assert [path for path, _ in api.calls] == [
        "/estimate/stages/reformulate",
        "/retrieval/search",
        "/estimate/stages/assemble",
        "/estimate/stages/generate",
    ]
    assert api.calls[1][1]["X-API-Key"] == "clave-retrieval"
    assert {metric.label: metric.value for metric in app.metric}[
        "Días de ingeniería"
    ] == "8"


def test_step_by_step_stops_on_soft_fail(page):
    api = FakeApi(low_confidence=True)
    app = page(api)
    app.radio[0].set_value("Paso a paso").run()

    app.button[0].click().run()

    assert [path for path, _ in api.calls][-1] == "/retrieval/search"
    assert "No se llama al generador" in app.warning[0].value
