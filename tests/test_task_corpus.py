"""Corpus por tareas de la Sesión 9: generador, campo `module` y `chunk_type`.

Sin red ni OpenAI: el generador es puro y la ingesta se prueba solo por la
forma del payload (la ingesta real contra Postgres está en test_rag_pgvector).
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.generation.rag.chunking.structural import (
    JSONStructuralChunker,
    component_metadata,
    render_component_text,
)
from app.generation.rag.schemas import Budget, IngestRequest
from scripts.build_task_corpus import (
    CHUNK_TYPE,
    DOCUMENT_TYPE,
    generate_corpus,
    ingest_payload,
    main,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def budgets():
    raw = json.loads((ROOT / "data/budgets_sample.json").read_text(encoding="utf-8"))
    return [Budget.model_validate(item) for item in raw]


def test_generated_corpus_validates_as_budget():
    budgets = [Budget.model_validate(p) for p in generate_corpus(count=6, seed=1)]

    assert len(budgets) == 6
    for budget in budgets:
        assert budget.components
        assert all(c.module for c in budget.components)
        assert budget.total_estimated_hours == sum(
            c.estimated_hours for c in budget.components
        )


def test_generation_is_deterministic_for_a_seed():
    assert generate_corpus(count=4, seed=7) == generate_corpus(count=4, seed=7)
    assert generate_corpus(count=4, seed=7) != generate_corpus(count=4, seed=8)


def test_budget_and_component_ids_are_unique():
    corpus = generate_corpus()
    ids = [p["budget_id"] for p in corpus]
    assert len(ids) == len(set(ids))
    for project in corpus:
        component_ids = [c["component_id"] for c in project["components"]]
        assert len(component_ids) == len(set(component_ids))


def test_default_corpus_is_task_granular():
    """Lo que justifica el corpus: muchas tareas chicas en muchos módulos."""
    corpus = generate_corpus()
    tasks = [c for p in corpus for c in p["components"]]

    assert len(tasks) >= 120
    assert len({c["module"] for c in tasks}) >= 8
    assert max(c["estimated_hours"] for c in tasks) <= 72


def test_ingest_payload_marks_document_and_chunks():
    project = generate_corpus(count=1)[0]
    payload = ingest_payload(project)

    request = IngestRequest.model_validate(payload)
    assert request.document_type == DOCUMENT_TYPE
    assert request.chunk_type == CHUNK_TYPE == "historical_task"
    assert payload["source_path"].endswith(project["budget_id"])


def test_task_chunks_carry_their_module():
    budget = Budget.model_validate(generate_corpus(count=1)[0])
    task = budget.components[0]

    text = render_component_text(budget, task)
    chunks = JSONStructuralChunker().chunk([budget])

    assert f"Module: {task.module}\nComponent: {task.name}" in text
    assert component_metadata(budget, task)["module"] == task.module
    assert len(chunks) == len(budget.components)


def test_session_8_budgets_are_rendered_exactly_as_before(budgets):
    """Sin `module`, ni el texto embebido ni la metadata cambian."""
    budget = budgets[0]
    component = budget.components[0]

    assert component.module is None
    assert "Module:" not in render_component_text(budget, component)
    assert "module" not in component_metadata(budget, component)


def test_ingest_request_defaults_to_budget_component(budgets):
    request = IngestRequest(source_path="x.json", content=budgets[0])
    assert request.chunk_type == "budget_component"


@pytest.mark.parametrize("bad", ["", "Has Spaces", "drop;table", "x" * 51])
def test_ingest_request_rejects_odd_chunk_types(budgets, bad):
    with pytest.raises(ValidationError):
        IngestRequest(source_path="x.json", content=budgets[0], chunk_type=bad)


def test_generate_only_writes_the_json(tmp_path, capsys):
    out = tmp_path / "corpus.json"

    assert main(["--generate-only", "--count", "3", "--out", str(out)]) == 0

    assert out.exists()
    assert "3 proyectos" in capsys.readouterr().out


def test_ingest_reports_an_unreachable_api(tmp_path, capsys):
    out = tmp_path / "corpus.json"
    code = main(
        [
            "--ingest",
            "--count",
            "1",
            "--out",
            str(out),
            "--base-url",
            "http://127.0.0.1:9",
        ]
    )

    assert code == 1
    assert "ERROR" in capsys.readouterr().err
