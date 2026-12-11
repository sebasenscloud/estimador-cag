"""Orquestador del RAG (Sesión 9): transcripción → estimación fundamentada.

    guardrail → reformulación → retrieval (filtros + umbral) ─┬→ soft-fail → «insufficient»
                                                               └→ ensamblado → generación validada

Cada etapa vive en su módulo y es reusable sola (los endpoints por etapa usan
las mismas funciones). Acá solo se encadenan y se registra la traza: qué
brief salió, qué recuperó, qué entró al contexto, cuántas llamadas y cuánto
costó. Sin traza, un «insufficient» no se puede diagnosticar.

Soft-fail: si nada pasa el umbral, no se llama al generador. Una estimación
sin evidencia no tiene que costar una llamada para decir «no sé».

Basado en estimate_from_transcript de app/generation/rag/estimator.py del curso.
"""

import asyncio
import time
from collections.abc import Iterator
from contextlib import contextmanager

import structlog

from app.config import settings
from app.foundation.guardrails.input import check_input
from app.generation.rag.context_assembler import AssembledContext, assemble_context
from app.generation.rag.generator import GroundedEstimate, generate_grounded_estimate
from app.generation.rag.query_reformulator import reformulate_query
from app.generation.rag.retriever import SemanticRetriever
from app.generation.rag.schemas import (
    ContextTrace,
    Estimate,
    EstimateResponse,
    EstimateTrace,
    RetrievalFilters,
    RetrievalResult,
    RetrievalTrace,
)

logger = structlog.get_logger()

SOFT_FAIL_EXPLANATION = (
    "Ningún presupuesto histórico pasó el umbral de relevancia para este proyecto: "
    "no hay evidencia para estimarlo. Hace falta un proyecto comparable en el corpus "
    "o una descripción más concreta."
)


def insufficient_estimate(explanation: str = SOFT_FAIL_EXPLANATION) -> Estimate:
    """La estimación canónica sin evidencia: sin números, con explicación."""
    return Estimate(
        confidence="insufficient",
        reasoning="El retrieval no encontró presupuestos históricos relevantes.",
        insufficient_context_explanation=explanation,
    )


def context_trace(context: AssembledContext) -> ContextTrace:
    return ContextTrace(
        source_ids=[chunk.id for chunk in context.sources],
        dropped_ids=[chunk.id for chunk in context.dropped],
        budgets=context.budgets,
        tokens=context.tokens,
    )


def retrieval_trace(result: RetrievalResult) -> RetrievalTrace:
    return RetrievalTrace(
        filters=result.filters,
        candidates_evaluated=result.candidates_evaluated,
        retrieved=len(result.chunks),
        discarded_by_threshold=result.discarded_by_threshold,
        nearest_distance=result.nearest_distance,
        low_confidence=result.low_confidence,
    )


class RagEstimator:
    def __init__(self, retriever: SemanticRetriever) -> None:
        self._retriever = retriever

    async def estimate(self, transcript: str) -> EstimateResponse:
        """Corre el pipeline entero. Errores: `InputGuardrailViolation` y `RagError`."""
        stages: dict[str, int] = {}

        with _stage("guardrail", stages):
            await asyncio.to_thread(check_input, transcript)

        with _stage("reformulation", stages):
            reformulation = await asyncio.to_thread(reformulate_query, transcript)
        query = reformulation.query
        calls = [reformulation.metrics]

        with _stage("retrieval", stages):
            retrieval = await self._retriever.retrieve(
                reformulation.search_text, filters=RetrievalFilters.from_query(query)
            )

        context: AssembledContext | None = None
        grounded: GroundedEstimate | None = None
        if retrieval.low_confidence:
            logger.warning(
                "rag_soft_fail",
                nearest_distance=retrieval.nearest_distance,
                candidates=retrieval.candidates_evaluated,
            )
            estimate = insufficient_estimate()
        else:
            with _stage("assembly", stages):
                context = assemble_context(
                    retrieval.chunks,
                    max_tokens=settings.rag_max_context_tokens,
                    order=settings.rag_context_order,
                )
            with _stage("generation", stages):
                grounded = await asyncio.to_thread(
                    generate_grounded_estimate, query, context
                )
            estimate = grounded.estimate
            calls += grounded.calls

        costs = [call.cost_usd for call in calls]
        trace = EstimateTrace(
            query=query,
            reformulation_strategy=reformulation.strategy,
            search_text=reformulation.search_text,
            retrieval=retrieval_trace(retrieval),
            context=context_trace(context) if context else None,
            llm_calls=calls,
            cost_usd=None if None in costs else round(sum(costs), 6),
            citation_retry=grounded.citation_retry if grounded else False,
            coherence_retry=grounded.coherence_retry if grounded else False,
            unrepaired_citations=grounded.unrepaired_citations if grounded else [],
            declared_total=grounded.declared_total if grounded else None,
            stages_ms=stages,
        )
        logger.info(
            "rag_estimate_done",
            confidence=estimate.confidence,
            total_engineer_days=estimate.total_engineer_days,
            llm_calls=len(calls),
            cost_usd=trace.cost_usd,
            total_ms=sum(stages.values()),
        )
        return EstimateResponse(estimate=estimate, trace=trace)


@contextmanager
def _stage(name: str, stages: dict[str, int]) -> Iterator[None]:
    """Mide la etapa y la deja en la traza (y en el log si falla)."""
    start = time.perf_counter()
    try:
        yield
    except Exception as error:
        logger.error("rag_stage_failed", stage=name, error_type=type(error).__name__)
        raise
    finally:
        stages[name] = round((time.perf_counter() - start) * 1000)
