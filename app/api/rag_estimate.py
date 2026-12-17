"""Estimación RAG desde una transcripción (Sesión 9).

- `POST /api/v1/estimate/from-transcript`: el pipeline entero, con su traza.
- `POST /api/v1/estimate/stages/{reformulate,assemble,generate}`: el mismo
  pipeline de a una etapa, para ver (y depurar) cada artefacto intermedio. La
  etapa de retrieval es `POST /api/v1/retrieval/search`. Son sin estado: quien
  llama pasa la salida de una etapa a la siguiente.

Router fino, como los demás: validación en los schemas (422), API key
`ESTIMATE_API_KEY` en `X-API-Key` (401; 503 si el servidor no la tiene),
límite por key (429), guardrail de entrada (400), sin OPENAI_API_KEY (503) y
fallas del pipeline: LLM, embeddings o base (502).

`from-transcript` acepta `Idempotency-Key`: el mismo pedido repetido devuelve
la respuesta guardada sin volver a pagar el pipeline (con el header
`Idempotent-Replayed: true`); la misma key con otro cuerpo es un 409.

Basado en app/api/routers/estimate.py y estimate_stages.py del curso.
"""

import asyncio
from datetime import timedelta
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response

from app.api.rate_limiting import limiter
from app.api.search import get_retriever
from app.api.security import require_estimate_key
from app.config import settings
from app.foundation.guardrails.input import (
    InputGuardrailViolation,
    check_input,
    guardrail_detail,
)
from app.foundation.persistence.database import get_sessionmaker
from app.generation.rag.context_assembler import assemble_context
from app.generation.rag.errors import RagError
from app.generation.rag.generator import generate_grounded_estimate
from app.generation.rag.idempotency import IdempotencyStore, request_hash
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
router = APIRouter(
    prefix="/api/v1/estimate",
    tags=["rag-estimate"],
    dependencies=[Depends(require_estimate_key)],
)

IDEMPOTENCY_SCOPE = "estimate_from_transcript"
IdempotencyKey = Annotated[
    str | None,
    Header(
        alias="Idempotency-Key",
        min_length=8,
        max_length=128,
        pattern=r"^[A-Za-z0-9_\-:.]+$",
    ),
]


def get_rag_estimator(
    retriever: Annotated[SemanticRetriever, Depends(get_retriever)],
) -> RagEstimator:
    return RagEstimator(retriever)


def get_idempotency_store() -> IdempotencyStore:
    return IdempotencyStore(
        get_sessionmaker(), ttl=timedelta(hours=settings.idempotency_ttl_hours)
    )


@router.post("/from-transcript", response_model=EstimateResponse)
@limiter.limit(lambda: settings.rate_limit_estimate)
async def from_transcript(
    request: Request,
    response: Response,
    payload: EstimateRequest,
    estimator: Annotated[RagEstimator, Depends(get_rag_estimator)],
    store: Annotated[IdempotencyStore, Depends(get_idempotency_store)],
    idempotency_key: IdempotencyKey = None,
) -> EstimateResponse:
    """Transcripción → estimación con citas, o «insufficient» si no hay evidencia."""
    fingerprint = request_hash(payload.model_dump())
    if idempotency_key:
        stored = await _lookup(store, idempotency_key)
        if stored is not None:
            if stored.request_hash != fingerprint:
                raise HTTPException(
                    status_code=409,
                    detail="Esa Idempotency-Key ya se usó con otro pedido.",
                )
            logger.info("idempotency_replay", scope=IDEMPOTENCY_SCOPE)
            response.headers["Idempotent-Replayed"] = "true"
            return EstimateResponse.model_validate(stored.response)

    try:
        result = await estimator.estimate(payload.transcript)
    except InputGuardrailViolation as error:
        raise HTTPException(status_code=400, detail=guardrail_detail(error)) from error
    except RagError as error:
        raise _pipeline_error(error, "from_transcript") from error

    if idempotency_key:
        await _save(store, idempotency_key, fingerprint, result)
    return result


@router.post("/stages/reformulate", response_model=ReformulateResult)
@limiter.limit(lambda: settings.rate_limit_stages)
async def stage_reformulate(
    request: Request, payload: ReformulateRequest
) -> ReformulateResult:
    """Etapa 1: transcripción → brief estructurado y texto de búsqueda."""
    try:
        await asyncio.to_thread(check_input, payload.transcript)
        reformulation = await asyncio.to_thread(reformulate_query, payload.transcript)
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
@limiter.limit(lambda: settings.rate_limit_stages)
def stage_assemble(request: Request, payload: AssembleRequest) -> AssembleResult:
    """Etapa 3: chunks → bloque de contexto (puro, sin LLM ni base)."""
    context = assemble_context(
        payload.chunks,
        max_tokens=payload.max_tokens or settings.rag_max_context_tokens,
        order=settings.rag_context_order,
    )
    trace = context_trace(context)
    return AssembleResult(context=context.text, **trace.model_dump())


@router.post("/stages/generate", response_model=GenerateResult)
@limiter.limit(lambda: settings.rate_limit_stages)
async def stage_generate(request: Request, payload: GenerateRequest) -> GenerateResult:
    """Etapa 4: brief + chunks → estimación validada (con los mismos reintentos)."""
    context = assemble_context(
        payload.chunks,
        max_tokens=payload.max_tokens or settings.rag_max_context_tokens,
        order=settings.rag_context_order,
    )
    try:
        grounded = await asyncio.to_thread(
            generate_grounded_estimate, payload.query, context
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


async def _lookup(store: IdempotencyStore, key: str):
    """Si la base falla, se sigue sin idempotencia (fail open, con log): la
    estimación no tiene efectos secundarios, a lo sumo se paga dos veces."""
    try:
        return await store.get(key, scope=IDEMPOTENCY_SCOPE)
    except Exception as error:  # noqa: BLE001
        logger.warning(
            "idempotency_unavailable", op="get", error_type=type(error).__name__
        )
        return None


async def _save(store: IdempotencyStore, key: str, fingerprint: str, result) -> None:
    try:
        await store.put(
            key,
            scope=IDEMPOTENCY_SCOPE,
            request_hash=fingerprint,
            response=result.model_dump(mode="json"),
        )
    except Exception as error:  # noqa: BLE001
        logger.warning(
            "idempotency_unavailable", op="put", error_type=type(error).__name__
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
