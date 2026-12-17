"""Embeddings: POST /api/v1/embeddings/ingest y /compare.

- ingest (Sesión 8): persiste UN presupuesto como documento + chunks con su
  embedding, en una sola transacción, y devuelve ids y métricas (ya no los
  vectores). Un source_path repetido → 409 con el id existente.
- compare (Sesión 7): varias estrategias de chunking sobre los mismos
  presupuestos, en memoria.

Router fino: traduce las excepciones del servicio a códigos HTTP; la
orquestación chunk → embed → persist vive en RagIngestService.

Basado en app/api/embeddings.py del curso. Diferencias: prefijo /api/v1;
sin OPENAI_API_KEY responde 503 con el motivo, y si falla la API de
embeddings o la base, 502 (el curso: 500 genérico).
"""

from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from app.foundation.persistence.database import get_sessionmaker
from app.generation.rag.analysis.comparison import (
    ChunkingComparator,
    CompareRequest,
    CompareResponse,
)
from app.generation.rag.chunking.strategies import (
    ALL_STRATEGIES,
    API_STRATEGIES,
    build_chunkers,
)
from app.generation.rag.embedding.embedder import MissingOpenAIKeyError, OpenAIEmbedder
from app.generation.rag.ingest_service import DuplicateDocumentError, RagIngestService
from app.generation.rag.schemas import IngestRequest, IngestResponse

logger = structlog.get_logger()
router = APIRouter(prefix="/api/v1/embeddings", tags=["embeddings"])


def get_embedder() -> OpenAIEmbedder:
    try:
        return OpenAIEmbedder()
    except MissingOpenAIKeyError as error:
        logger.error("embeddings_unavailable", reason="missing_openai_key")
        raise HTTPException(status_code=503, detail=str(error)) from error


def get_ingest_service(
    embedder: Annotated[OpenAIEmbedder, Depends(get_embedder)],
) -> RagIngestService:
    return RagIngestService(embedder=embedder, session_factory=get_sessionmaker())


@router.post(
    "/ingest",
    response_model=IngestResponse,
    responses={409: {"description": "Documento ya ingerido: devuelve su document_id"}},
)
async def ingest(
    request: IngestRequest,
    service: Annotated[RagIngestService, Depends(get_ingest_service)],
) -> IngestResponse | JSONResponse:
    """Persiste un presupuesto como documento + chunks embebidos (una transacción)."""
    logger.info(
        "embeddings_ingest_received",
        source_path=request.source_path,
        document_type=request.document_type,
        chunk_type=request.chunk_type,
    )
    try:
        return await service.ingest(
            source_path=request.source_path,
            document_type=request.document_type,
            budget=request.content,
            chunk_type=request.chunk_type,
        )
    except DuplicateDocumentError as duplicate:
        # JSONResponse (no HTTPException) para respetar la forma del enunciado:
        # {"detail": ..., "document_id": ...} en el nivel superior.
        logger.info(
            "embeddings_ingest_duplicate",
            source_path=request.source_path,
            document_id=duplicate.document_id,
        )
        return JSONResponse(
            status_code=409,
            content={
                "detail": "Document already ingested",
                "document_id": duplicate.document_id,
            },
        )
    except Exception as error:
        logger.error(
            "embeddings_ingest_failed",
            error_type=type(error).__name__,
            error=str(error)[:300],
        )
        raise HTTPException(
            status_code=502,
            detail="Falló la ingesta (API de embeddings o base de datos).",
        ) from error


def get_optional_embedder() -> OpenAIEmbedder | None:
    try:
        return OpenAIEmbedder()
    except MissingOpenAIKeyError:
        return None


@router.post("/compare", response_model=CompareResponse)
def compare(
    request: CompareRequest,
    embedder: Annotated[OpenAIEmbedder | None, Depends(get_optional_embedder)],
) -> CompareResponse:
    """Corre varias estrategias sobre los mismos presupuestos y las compara.

    Devuelve las estadísticas de cada una y, si hay consultas, el top-k de
    chunks que recupera cada estrategia. Nada se persiste. Las estrategias
    semantic, propositional y contextual_retrieval llaman a una API durante el
    chunkeo: tienen costo (informado en ingestion_cost_usd).
    """
    names = request.strategies or list(ALL_STRATEGIES)
    unknown = sorted(set(names) - set(ALL_STRATEGIES))
    if unknown:
        raise HTTPException(
            status_code=400, detail=f"Estrategia desconocida: {unknown}"
        )
    if embedder is None and (request.queries or "semantic" in names):
        raise HTTPException(
            status_code=503,
            detail="Las consultas y la estrategia semantic necesitan OPENAI_API_KEY.",
        )
    logger.info(
        "embeddings_compare_received",
        total_budgets=len(request.budgets),
        strategies=names,
        api_strategies=[n for n in names if n in API_STRATEGIES],
        n_queries=len(request.queries),
    )
    comparator = ChunkingComparator(build_chunkers(names, embedder), embedder)
    try:
        stats = comparator.compute_stats(request.budgets)
        queries = comparator.run_queries(
            request.budgets, request.queries, request.top_k
        )
    except Exception as error:
        logger.error(
            "embeddings_compare_failed",
            error_type=type(error).__name__,
            error=str(error)[:300],
        )
        raise HTTPException(
            status_code=502, detail="Falló la comparación de chunking."
        ) from error
    return CompareResponse(stats_per_strategy=stats, queries_per_strategy=queries)
