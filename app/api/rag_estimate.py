"""Estimación RAG desde una transcripción (Sesión 9).

- `POST /api/v1/estimate/from-transcript`: el pipeline entero, con su traza.
- `POST /api/v1/estimate/stages/{reformulate,assemble,generate}`: el mismo
  pipeline de a una etapa, para ver (y depurar) cada artefacto intermedio. La
  etapa de retrieval es `POST /api/v1/retrieval/search`. Son sin estado: quien
  llama pasa la salida de una etapa a la siguiente.

Router fino, como los demás: validación en los schemas (422), guardrail de
entrada → 400, sin OPENAI_API_KEY → 503, fallas del pipeline (LLM, embeddings,
base) → 502.

Basado en app/api/routers/estimate.py y estimate_stages.py del curso.
"""

import asyncio
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.api.search import get_retriever
from app.config import settings
from app.foundation.guardrails.input import (
    InputGuardrailViolation,
    check_input,
    guardrail_detail,
)
from app.generation.rag.context_assembler import assemble_context
from app.generation.rag.errors import RagError
from app.generation.rag.generator import generate_grounded_estimate
from app.generation.rag.pipeline import RagEstimator, context_trace
from app.generation.rag.query_reformulator import reformulate_query
from app.generation.rag.retriever import SemanticRetriever
from app.generation.rag.schemas import (
    AssembleRequest,
    AssembleResult,
    EstimateRequest,
    EstimateResponse,
    GenerateRequest,
    GenerateResult,
    ReformulateRequest,
    ReformulateResult,
)

logger = structlog.get_logger()
router = APIRouter(prefix="/api/v1/estimate", tags=["rag-estimate"])


def get_rag_estimator(
    retriever: Annotated[SemanticRetriever, Depends(get_retriever)],
) -> RagEstimator:
    return RagEstimator(retriever)


@router.post("/from-transcript", response_model=EstimateResponse)
async def from_transcript(
    request: EstimateRequest,
    estimator: Annotated[RagEstimator, Depends(get_rag_estimator)],
) -> EstimateResponse:
    """Transcripción → estimación con citas, o «insufficient» si no hay evidencia."""
    try:
        return await estimator.estimate(request.transcript)
    except InputGuardrailViolation as error:
        raise HTTPException(status_code=400, detail=guardrail_detail(error)) from error
    except RagError as error:
        raise _pipeline_error(error, "from_transcript") from error


@router.post("/stages/reformulate", response_model=ReformulateResult)
async def stage_reformulate(request: ReformulateRequest) -> ReformulateResult:
    """Etapa 1: transcripción → brief estructurado y texto de búsqueda."""
    try:
        await asyncio.to_thread(check_input, request.transcript)
        reformulation = await asyncio.to_thread(reformulate_query, request.transcript)
    except InputGuardrailViolation as error:
        raise HTTPException(status_code=400, detail=guardrail_detail(error)) from error
    except RagError as error:
        raise _pipeline_error(error, "reformulate") from error
    return ReformulateResult(
        query=reformulation.query,
        strategy=reformulation.strategy,
        search_text=reformulation.search_text,
        llm_call=reformulation.metrics,
    )


@router.post("/stages/assemble", response_model=AssembleResult)
def stage_assemble(request: AssembleRequest) -> AssembleResult:
    """Etapa 3: chunks → bloque de contexto (puro, sin LLM ni base)."""
    context = assemble_context(
        request.chunks,
        max_tokens=request.max_tokens or settings.rag_max_context_tokens,
        order=settings.rag_context_order,
    )
    trace = context_trace(context)
    return AssembleResult(context=context.text, **trace.model_dump())


@router.post("/stages/generate", response_model=GenerateResult)
async def stage_generate(request: GenerateRequest) -> GenerateResult:
    """Etapa 4: brief + chunks → estimación validada (con los mismos reintentos)."""
    context = assemble_context(
        request.chunks,
        max_tokens=request.max_tokens or settings.rag_max_context_tokens,
        order=settings.rag_context_order,
    )
    try:
        grounded = await asyncio.to_thread(
            generate_grounded_estimate, request.query, context
        )
    except RagError as error:
        raise _pipeline_error(error, "generate") from error
    return GenerateResult(
        estimate=grounded.estimate,
        context=context_trace(context),
        llm_calls=grounded.calls,
        citation_retry=grounded.citation_retry,
        coherence_retry=grounded.coherence_retry,
        unrepaired_citations=grounded.unrepaired_citations,
        declared_total=grounded.declared_total,
    )


def _pipeline_error(error: RagError, endpoint: str) -> HTTPException:
    logger.error(
        "rag_endpoint_failed",
        endpoint=endpoint,
        error_type=type(error).__name__,
        error=str(error)[:200],
    )
    return HTTPException(
        status_code=502, detail=f"Falló el pipeline RAG ({type(error).__name__})."
    )
