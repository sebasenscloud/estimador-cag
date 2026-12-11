"""Retriever semántico sobre el vector store (Sesión 8).

Embebe la consulta con el MISMO modelo que se usó al ingerir (mezclar modelos
vuelve las distancias incomparables) y ordena los chunks por distancia coseno
en SQL. Todavía sin índice vectorial ni filtros por metadata: el vivo los
construye sobre esta línea de base.

`search_time_ms` incluye el embedding de la consulta (la llamada a OpenAI) y
la consulta SQL: es la latencia que ve quien llama.

Portado de app/generation/rag/retriever.py del curso.
"""

import asyncio
import time

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.schemas import SearchHit, SearchResponse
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
