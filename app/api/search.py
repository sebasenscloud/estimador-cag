"""POST /api/v1/search: búsqueda semántica sobre el corpus persistido.

Router fino: la validación vive en SearchRequest (k fuera de 1..50 → 422) y
el embedding + ranking en SQL, en SemanticRetriever. Un corpus vacío es un
200 sin resultados, no un error.

Basado en app/api/search.py del curso. Diferencias: prefijo /api/v1; sin
OPENAI_API_KEY responde 503 y, si falla la API o la base, 502.
"""

from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.api.embeddings import get_embedder
from app.foundation.persistence.database import get_sessionmaker
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.retriever import SemanticRetriever
from app.generation.rag.schemas import SearchRequest, SearchResponse

logger = structlog.get_logger()
router = APIRouter(prefix="/api/v1", tags=["search"])


def get_retriever(
    embedder: Annotated[OpenAIEmbedder, Depends(get_embedder)],
) -> SemanticRetriever:
    return SemanticRetriever(embedder=embedder, session_factory=get_sessionmaker())


@router.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    retriever: Annotated[SemanticRetriever, Depends(get_retriever)],
) -> SearchResponse:
    """Los k chunks más cercanos a la consulta por distancia coseno."""
    try:
        return await retriever.search(query=request.query, k=request.k)
    except Exception as error:
        logger.error(
            "search_failed", error_type=type(error).__name__, error=str(error)[:300]
        )
        raise HTTPException(
            status_code=502,
            detail="Falló la búsqueda (API de embeddings o base de datos).",
        ) from error
