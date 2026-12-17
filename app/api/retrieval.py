"""POST /api/v1/retrieval/search: retrieval con umbral, filtros y soft-fail (Sesión 9).

Es la búsqueda canónica del pipeline RAG. Reemplaza a POST /api/v1/search (la
k-NN pura de la Sesión 8, que queda por compatibilidad): además de rankear,
filtra por metadata (sector, tipo de chunk, año), corta por umbral de distancia
y, si nada lo pasa, responde 200 con `low_confidence: true` en lugar de
devolver los k menos malos.

Router fino: la validación vive en RetrievalRequest (422) y la lógica en
SemanticRetriever.retrieve. API key `RETRIEVAL_API_KEY` en `X-API-Key` (401;
503 si el servidor no la tiene) y límite por key (429). Sin OPENAI_API_KEY →
503; si falla la API de embeddings o la base → 502.

Basado en app/api/routers/retrieval.py del curso (session_09_live).
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.rate_limiting import limiter
from app.api.search import get_retriever
from app.api.security import require_retrieval_key
from app.config import settings
from app.generation.rag.errors import RetrievalError
from app.generation.rag.retriever import SemanticRetriever
from app.generation.rag.schemas import RetrievalRequest, RetrievalResult

router = APIRouter(
    prefix="/api/v1/retrieval",
    tags=["retrieval"],
    dependencies=[Depends(require_retrieval_key)],
)


@router.post("/search", response_model=RetrievalResult)
@limiter.limit(lambda: settings.rate_limit_retrieval)
async def retrieval_search(
    request: Request,
    payload: RetrievalRequest,
    retriever: Annotated[SemanticRetriever, Depends(get_retriever)],
) -> RetrievalResult:
    """Chunks relevantes (filtros + top-k + umbral), o soft-fail si no hay evidencia."""
    try:
        return await retriever.retrieve(
            payload.query,
            top_k=payload.top_k,
            distance_threshold=payload.distance_threshold,
            filters=payload.filters,
        )
    except RetrievalError as error:
        raise HTTPException(
            status_code=502,
            detail="Falló el retrieval (API de embeddings o base de datos).",
        ) from error
