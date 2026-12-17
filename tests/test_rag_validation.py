"""Validación posterior a la generación (Sesión 9): citas, coherencia y totales."""

import pytest

from app.generation.rag import generator
from app.generation.rag.context_assembler import AssembledContext
from app.generation.rag.errors import MalformedEstimateError
from app.generation.rag.generator import generate_grounded_estimate
from app.generation.rag.schemas import (
    Estimate,
    EstimationQuery,
    RetrievedChunk,
    SourceCitation,
    TaskItem,
    WorkModule,
)
from app.generation.rag.validation import (
    check_coherence,
    cited_ids,
    drop_citations,
    reconcile_totals,
    validate_citations,
)
from tests.conftest import llm_call

QUERY = EstimationQuery(function="Online store", sector="ecommerce")


def estimate(task_sources=((1,), (2,)), days=(5, 3), total=8, global_ids=(1,), **extra):
    tasks = [
        TaskItem(name=f"t{i}", engineer_days=d, sources=list(s))
        for i, (s, d) in enumerate(zip(task_sources, days, strict=True))
    ]
    return Estimate(
        total_engineer_days=total,
        modules=[WorkModule(name="M", tasks=tasks)],
        sources=[
            SourceCitation(source_id=i, relevance="primary", used_for="x")
            for i in global_ids
        ],
        confidence=extra.pop("confidence", "medium"),
        reasoning="r",
        **extra,
    )


INSUFFICIENT = Estimate(
    confidence="insufficient",
    reasoning="r",
    insufficient_context_explanation="No hay presupuestos de logística.",
)


def context(ids=(1, 2)):
    sources = [
        RetrievedChunk(
            id=i,
            document_id=1,
            chunk_type="historical_task",
            content="c",
            distance=0.4,
            metadata={},
        )
        for i in ids
    ]
    return AssembledContext(text="<budget/>", sources=sources)


# --- funciones puras ------------------------------------------------------------


def test_cited_ids_include_global_and_task_citations():
    assert cited_ids(estimate(task_sources=((1, 7), (2,)), global_ids=(9,))) == {
        1,
        2,
        7,
        9,
    }


def test_fabricated_ids_are_the_ones_outside_the_visible_context():
    assert validate_citations(estimate(task_sources=((1, 99), (2,))), {1, 2}) == [99]
    assert validate_citations(estimate(), {1, 2}) == []


def test_drop_citations_removes_them_everywhere():
    cleaned = drop_citations(
        estimate(task_sources=((1, 99), (2,)), global_ids=(1, 99)), {99}
    )

    assert cited_ids(cleaned) == {1, 2}


@pytest.mark.parametrize(
    ("candidate", "coherent"),
    [
        (estimate(), True),
        (INSUFFICIENT, True),
        (INSUFFICIENT.model_copy(update={"total_engineer_days": 40}), False),
        (
            INSUFFICIENT.model_copy(update={"insufficient_context_explanation": None}),
            False,
        ),
        (INSUFFICIENT.model_copy(update={"modules": estimate().modules}), False),
        (Estimate(confidence="high", reasoning="sin tareas"), False),
    ],
)
def test_coherence(candidate, coherent):
    assert check_coherence(candidate) is coherent


def test_totals_are_fixed_by_code_not_by_another_llm_call():
    fixed, declared = reconcile_totals(estimate(days=(5, 3), total=67))

    assert (fixed.total_engineer_days, declared) == (8, 67)
    assert reconcile_totals(estimate()) == (estimate(), None)
    assert reconcile_totals(INSUFFICIENT) == (INSUFFICIENT, None)


# --- generación con validación (LLM falso) -------------------------------------------


@pytest.fixture
def scripted_llm(monkeypatch):
    """El LLM devuelve, en orden, las estimaciones del guion."""
    prompts = []

    def install(*results):
        queue = list(results)

        def fake(system, user, response_model, **kwargs):
            prompts.append(user)
            return llm_call(queue.pop(0), purpose=kwargs["purpose"])

        monkeypatch.setattr(generator, "generate_structured", fake)
        return prompts

    return install


def test_clean_estimate_costs_a_single_call(scripted_llm):
    scripted_llm(estimate())

    result = generate_grounded_estimate(QUERY, context())

    assert len(result.calls) == 1
    assert not (result.citation_retry or result.coherence_retry)
    assert result.estimate == estimate()


def test_fabricated_citations_trigger_one_retry_with_the_valid_ids(scripted_llm):
    prompts = scripted_llm(estimate(task_sources=((1, 99), (2,))), estimate())

    result = generate_grounded_estimate(QUERY, context())

    assert result.citation_retry and len(result.calls) == 2
    assert "[99]" in prompts[1] and "[1, 2]" in prompts[1]
    assert result.unrepaired_citations == []
    assert result.estimate.confidence == "medium"


def test_unrepaired_citations_are_removed_and_confidence_drops(scripted_llm):
    bad = estimate(task_sources=((1, 99), (2,)), global_ids=(99,))
    scripted_llm(bad, bad)

    result = generate_grounded_estimate(QUERY, context())

    assert result.unrepaired_citations == [99]
    assert 99 not in cited_ids(result.estimate)
    assert result.estimate.confidence == "low"


def test_incoherent_estimate_is_repaired_once(scripted_llm):
    incoherent = INSUFFICIENT.model_copy(update={"total_engineer_days": 40})
    prompts = scripted_llm(incoherent, INSUFFICIENT)

    result = generate_grounded_estimate(QUERY, context())

    assert result.coherence_retry and result.estimate == INSUFFICIENT
    assert "incoherente" in prompts[1]


def test_still_incoherent_after_the_retry_is_an_error(scripted_llm):
    incoherent = INSUFFICIENT.model_copy(update={"total_engineer_days": 40})
    scripted_llm(incoherent, incoherent)

    with pytest.raises(MalformedEstimateError):
        generate_grounded_estimate(QUERY, context())


def test_wrong_total_is_reconciled_without_another_call(scripted_llm):
    scripted_llm(estimate(days=(5, 3), total=67))

    result = generate_grounded_estimate(QUERY, context())

    assert len(result.calls) == 1
    assert (result.estimate.total_engineer_days, result.declared_total) == (8, 67)
