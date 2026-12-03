"""POST /api/v1/embeddings/ingest: presupuestos → chunks → vectores.

Router fino: orquesta chunker → embedder → respuesta y traduce fallas a
códigos HTTP. Sin lógica de negocio. Los vectores vuelven por HTTP y NO se
guardan: la persistencia en pgvector y el retriever son de la Sesión 8.

Basado en app/api/embeddings.py del curso (session_07_live). Diferencias:
prefijo /api/v1 como el resto de la API, y sin OPENAI_API_KEY responde 503
(servicio no disponible, con el motivo) en lugar de un 500 genérico.
"""

from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.generation.rag.chunking.structural import JSONStructuralChunker
from app.generation.rag.embedding.embedder import (
    MissingOpenAIKeyError,
    OpenAIEmbedder,
    estimated_cost_usd,
)
from app.generation.rag.schemas import IngestRequest, IngestResponse, IngestStats

logger = structlog.get_logger()
router = APIRouter(prefix="/api/v1/embeddings", tags=["embeddings"])


def get_chunker() -> JSONStructuralChunker:
    return JSONStructuralChunker()


def get_embedder() -> OpenAIEmbedder:
    try:
        return OpenAIEmbedder()
    except MissingOpenAIKeyError as error:
        logger.error("embeddings_unavailable", reason="missing_openai_key")
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("/ingest", response_model=IngestResponse)
def ingest(
    request: IngestRequest,
    chunker: Annotated[JSONStructuralChunker, Depends(get_chunker)],
    embedder: Annotated[OpenAIEmbedder, Depends(get_embedder)],
) -> IngestResponse:
    """Chunkea los presupuestos, embebe cada chunk y devuelve vectores y estadísticas."""
    chunks = chunker.chunk(request.budgets)
    logger.info(
        "embeddings_ingest_received",
        total_budgets=len(request.budgets),
        total_chunks=len(chunks),
    )
    try:
        embedded = embedder.embed_many(chunks)
    except Exception as error:
        logger.error(
            "embeddings_ingest_failed",
            error_type=type(error).__name__,
            error=str(error)[:300],
        )
        raise HTTPException(
            status_code=502, detail="Falló la API de embeddings."
        ) from error

    total_tokens = sum(chunk.token_count for chunk in embedded)
    stats = IngestStats(
        total_budgets=len(request.budgets),
        total_chunks=len(embedded),
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost_usd(total_tokens),
    )
    logger.info("embeddings_ingest_done", **stats.model_dump())
    return IngestResponse(chunks=embedded, stats=stats)
