"""Retriever semántico sobre el vector store (Sesiones 8 y 9).

Sesión 9: `retrieve` agrega lo que separa «lo más parecido» de «lo relevante»:
filtros estructurales sobre la metadata, umbral de distancia y soft-fail
(`low_confidence`) cuando nada lo pasa. `search` queda como la búsqueda k-NN
pura de la Sesión 8 (la usa POST /api/v1/search).

Las dos embeben la consulta con el MISMO modelo que se usó al ingerir (mezclar
modelos vuelve las distancias incomparables) y ordenan por distancia coseno en
SQL, con el índice HNSW de la Sesión 8.

`search_time_ms` incluye el embedding de la consulta (la llamada a OpenAI) y
la consulta SQL: es la latencia que ve quien llama.

Portado de app/generation/rag/retriever.py del curso.
"""

import asyncio
import time

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.errors import RetrievalError
from app.generation.rag.schemas import (
    RetrievalFilters,
    RetrievalResult,
    RetrievedChunk,
    SearchHit,
    SearchResponse,
)
from app.generation.rag.store.repository import ChunkStore

logger = structlog.get_logger()


class SemanticRetriever:
    def __init__(
        self,
        embedder: OpenAIEmbedder,
        session_factory: async_sessionmaker[AsyncSession],
        store: ChunkStore | None = None,
    ) -> None:
        self._embedder = embedder
        self._session_factory = session_factory
        self._store = store or ChunkStore()

    async def search(self, *, query: str, k: int) -> SearchResponse:
        started = time.perf_counter()
        # Cliente de OpenAI síncrono → hilo, como en la ingesta.
        query_vector = await asyncio.to_thread(self._embedder.embed_one, query)
        async with self._session_factory() as session:
            rows = await self._store.search(session, query_vector=query_vector, k=k)

        response = SearchResponse(
            query=query,
            k=k,
            search_time_ms=round((time.perf_counter() - started) * 1000),
            results=[
                SearchHit(
                    chunk_id=row.id,
                    document_id=row.document_id,
                    chunk_type=row.chunk_type,
                    content=row.content,
                    distance=round(float(row.distance), 6),
                    metadata=row.metadata_,
                )
                for row in rows
            ],
        )
        logger.info(
            "rag_search_done",
            query=query[:80],
            k=k,
            results=len(response.results),
            search_time_ms=response.search_time_ms,
        )
        return response

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        distance_threshold: float | None = None,
        filters: RetrievalFilters | None = None,
    ) -> RetrievalResult:
        """Embebe `query` y recupera con filtros + umbral (ver `retrieve_vector`)."""
        try:
            vector = await asyncio.to_thread(self._embedder.embed_one, query)
        except Exception as error:
            logger.error(
                "rag_retrieval_embedding_failed",
                error_type=type(error).__name__,
                error=str(error)[:200],
            )
            raise RetrievalError("Falló el embedding de la consulta.") from error
        return await self.retrieve_vector(
            vector, top_k=top_k, distance_threshold=distance_threshold, filters=filters
        )

    async def retrieve_vector(
        self,
        query_vector: list[float],
        *,
        top_k: int | None = None,
        distance_threshold: float | None = None,
        filters: RetrievalFilters | None = None,
    ) -> RetrievalResult:
        """Top-k dentro de los filtros y, DESPUÉS del LIMIT, el umbral.

        1. Filtros estructurales en el WHERE (acotan el espacio).
        2. ORDER BY distancia + LIMIT top_k (lo resuelve el índice HNSW).
        3. Umbral: quedan los que tienen distance < umbral (estricto, igual que
           pgvector-health). Va después del LIMIT por la trampa de los
           iterative scans (ver `ChunkStore.search_filtered`).
        4. A los que quedan se les suman los totales de su presupuesto padre
           (componentes y horas), para que la generación vea la escala.
        5. Nada pasó → soft-fail: `chunks=[]`, `low_confidence=True`.

        `top_k` y `distance_threshold` en None usan RAG_TOP_K y
        RAG_DISTANCE_THRESHOLD.
        """
        top_k = top_k or settings.rag_top_k
        threshold = distance_threshold or settings.rag_distance_threshold
        filters = filters or RetrievalFilters()
        started = time.perf_counter()
        try:
            async with self._session_factory() as session:
                rows, candidates = await self._store.search_filtered(
                    session, query_vector=query_vector, top_k=top_k, filters=filters
                )
                kept = [row for row in rows if float(row.distance) < threshold]
                totals = await self._store.budget_totals(
                    session, sorted({row.document_id for row in kept})
                )
        except Exception as error:
            logger.error(
                "rag_retrieval_failed",
                error_type=type(error).__name__,
                error=str(error)[:200],
            )
            raise RetrievalError("Falló la consulta al vector store.") from error

        result = RetrievalResult(
            chunks=[_retrieved_chunk(row, totals.get(row.document_id)) for row in kept],
            low_confidence=not kept,
            top_k=top_k,
            distance_threshold=threshold,
            filters=filters,
            candidates_evaluated=candidates,
            discarded_by_threshold=len(rows) - len(kept),
            nearest_distance=round(float(rows[0].distance), 6) if rows else None,
            search_time_ms=round((time.perf_counter() - started) * 1000),
        )
        log = logger.warning if result.low_confidence else logger.info
        log(
            "rag_retrieval_done",
            results=len(result.chunks),
            low_confidence=result.low_confidence,
            candidates=candidates,
            discarded_by_threshold=result.discarded_by_threshold,
            nearest_distance=result.nearest_distance,
            top_k=top_k,
            distance_threshold=threshold,
            filters=filters.model_dump(exclude_none=True),
            search_time_ms=result.search_time_ms,
        )
        return result


def _retrieved_chunk(row, totals: tuple[int, int] | None = None) -> RetrievedChunk:
    """Fila → chunk tipado; la metadata y los totales del padre quedan a mano."""
    metadata = row.metadata_ or {}
    components, total_hours = totals or (None, None)
    return RetrievedChunk(
        id=row.id,
        document_id=row.document_id,
        chunk_type=row.chunk_type,
        content=row.content,
        distance=round(float(row.distance), 6),
        budget_id=metadata.get("budget_id"),
        sector=metadata.get("client_sector"),
        year=metadata.get("year"),
        module=metadata.get("module"),
        estimated_hours=metadata.get("estimated_hours"),
        budget_total_hours=total_hours,
        budget_components=components,
        metadata=metadata,
    )
