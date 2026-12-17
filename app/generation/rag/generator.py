"""Generación fundamentada (Sesión 9): brief + contexto ensamblado → `Estimate`.

Una sola llamada al LLM con Instructor (`Estimate` como response_model). Las
reglas de fundamentación viven en el prompt versionado
(`prompts/rag_generation/v1`): solo las fuentes, citar cada tarea, nunca
inventar ids, supuestos explícitos y `confidence="insufficient"` cuando el
contexto no alcanza.

Lo que el prompt no puede garantizar (que las citas existan, que
«insuficiente» venga sin números, que el total sume) lo verifica
`validation.py` después; el orquestador decide si reintenta con `feedback`.

Basado en generate_estimate de app/generation/rag/estimator.py del curso.
"""

from dataclasses import dataclass, field

import structlog

from app.config import settings
from app.foundation.llm.metrics import LLMCallMetrics
from app.foundation.llm.wrapper import (
    InvalidLLMOutputError,
    LLMCall,
    LLMProviderError,
    generate_structured,
)
from app.foundation.prompts.loader import render_rag_generation_prompt
from app.generation.rag.context_assembler import AssembledContext
from app.generation.rag.errors import GenerationError, MalformedEstimateError
from app.generation.rag.schemas import Estimate, EstimationQuery
from app.generation.rag.validation import (
    check_coherence,
    drop_citations,
    reconcile_totals,
    validate_citations,
)

logger = structlog.get_logger()

PROMPT_VERSION = "v1"


def generate_estimate(
    query: EstimationQuery, context: str, *, feedback: str | None = None
) -> LLMCall[Estimate]:
    """Genera la estimación; `feedback` agrega una corrección para un reintento.

    Síncrona, como el wrapper: desde código async se llama con
    `asyncio.to_thread`.
    """
    system, user = render_rag_generation_prompt(
        query, context, feedback=feedback, version=PROMPT_VERSION
    )
    try:
        call = generate_structured(
            system,
            user,
            Estimate,
            purpose="rag_generation",
            model=settings.generation_model or None,
            max_tokens=settings.rag_generation_max_tokens,
        )
    except (InvalidLLMOutputError, LLMProviderError) as error:
        logger.error(
            "rag_generation_failed",
            error_type=type(error).__name__,
            error=str(error)[:200],
        )
        raise GenerationError("Falló la generación de la estimación.") from error
    logger.info(
        "rag_estimate_generated",
        prompt_version=PROMPT_VERSION,
        confidence=call.result.confidence,
        modules=len(call.result.modules),
        total_engineer_days=call.result.total_engineer_days,
        retry=feedback is not None,
    )
    return call


COHERENCE_FEEDBACK = (
    'Tu respuesta anterior era incoherente. Si confidence es "insufficient", '
    "total_engineer_days y duration_weeks van en null, modules vacío e "
    "insufficient_context_explanation completo. Si no, desglosá módulos con tareas."
)


@dataclass(frozen=True)
class GroundedEstimate:
    """La estimación validada y lo que costó llegar a ella.

    `unrepaired_citations` son los ids inventados que siguieron después del
    reintento (ya quitados de la estimación). `declared_total` es el total que
    el modelo había dado si no sumaba sus tareas (ya corregido).
    """

    estimate: Estimate
    calls: list[LLMCallMetrics] = field(default_factory=list)
    citation_retry: bool = False
    coherence_retry: bool = False
    unrepaired_citations: list[int] = field(default_factory=list)
    declared_total: int | None = None


def citation_feedback(fabricated: list[int], valid_ids: set[int]) -> str:
    return (
        f"Tu respuesta anterior citó ids que no existen en el contexto: {fabricated}. "
        f"Los únicos ids válidos son: {sorted(valid_ids)}. Corregí las citas; "
        "lo que no tenga fuente va como supuesto."
    )


def generate_grounded_estimate(
    query: EstimationQuery, context: AssembledContext
) -> GroundedEstimate:
    """Genera y valida: citas (1 reintento), coherencia (1 reintento), totales.

    Cada reintento es una llamada completa más: por eso hay como mucho uno por
    tipo de falla, y la aritmética la corrige el código.
    """
    call = generate_estimate(query, context.text)
    calls = [call.metrics]
    estimate = call.result
    valid_ids = context.source_ids

    citation_retry = False
    fabricated = validate_citations(estimate, valid_ids)
    if fabricated:
        citation_retry = True
        logger.warning("rag_fabricated_citations", fabricated=fabricated)
        call = generate_estimate(
            query, context.text, feedback=citation_feedback(fabricated, valid_ids)
        )
        calls.append(call.metrics)
        estimate = call.result
        fabricated = validate_citations(estimate, valid_ids)
        if fabricated:
            logger.warning("rag_citations_unrepaired", fabricated=fabricated)
            estimate = drop_citations(estimate, set(fabricated))
            if estimate.confidence != "insufficient":
                estimate = estimate.model_copy(update={"confidence": "low"})

    coherence_retry = False
    if not check_coherence(estimate):
        coherence_retry = True
        logger.warning("rag_incoherent_estimate", confidence=estimate.confidence)
        call = generate_estimate(query, context.text, feedback=COHERENCE_FEEDBACK)
        calls.append(call.metrics)
        estimate = drop_citations(
            call.result, set(validate_citations(call.result, valid_ids))
        )
        if not check_coherence(estimate):
            raise MalformedEstimateError(
                "La estimación sigue incoherente después del reintento de reparación."
            )

    estimate, declared_total = reconcile_totals(estimate)
    if declared_total is not None:
        logger.info(
            "rag_total_reconciled",
            declared=declared_total,
            tasks_sum=estimate.total_engineer_days,
        )
    return GroundedEstimate(
        estimate=estimate,
        calls=calls,
        citation_retry=citation_retry,
        coherence_retry=coherence_retry,
        unrepaired_citations=fabricated,
        declared_total=declared_total,
    )
