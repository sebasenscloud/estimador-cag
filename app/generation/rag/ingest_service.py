"""Ingesta persistente: documento → chunks → embeddings → Postgres, en UNA transacción.

Pasos, dentro de una sola sesión async (orden del enunciado de la Sesión 8):

1. ¿Ya existe un documento con ese source_path? → DuplicateDocumentError (409).
2. Crear la fila en `documents` (flush: tiene id, todavía sin commit).
3. Chunker estructural sobre el JSON.
4. Embeddings por lotes (una llamada a embeddings.create con todos los
   textos, no una por chunk).
5. Todas las filas de `chunks` con add_all.
6. Commit al salir del bloque `session.begin()`.

La transacción única es el punto: si el embedder falla en el paso 4, el
documento del paso 2 se deshace y no queda un `documents` huérfano sin chunks.

La guarda de duplicados es "chequear y después insertar" a nivel aplicación:
dos ingestas idénticas simultáneas podrían colarse. Alcanza para esta escala;
el arreglo robusto es un índice UNIQUE sobre source_path.

El cliente de OpenAI es síncrono: se corre en un hilo (asyncio.to_thread) para
no frenar el event loop mientras espera la API.

Basado en app/generation/rag/ingest_service.py del curso.
"""

import asyncio
import time

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.generation.rag.chunking.structural import JSONStructuralChunker
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.schemas import Budget, IngestResponse
from app.generation.rag.store.repository import BUDGET_COMPONENT, ChunkStore

logger = structlog.get_logger()


class DuplicateDocumentError(Exception):
    def __init__(self, document_id: int) -> None:
        super().__init__(f"Documento ya ingerido (id={document_id})")
        self.document_id = document_id


class RagIngestService:
    def __init__(
        self,
        embedder: OpenAIEmbedder,
        session_factory: async_sessionmaker[AsyncSession],
        chunker: JSONStructuralChunker | None = None,
        store: ChunkStore | None = None,
    ) -> None:
        self._embedder = embedder
        self._session_factory = session_factory
        self._chunker = chunker or JSONStructuralChunker()
        self._store = store or ChunkStore()

    async def ingest(
        self,
        *,
        source_path: str,
        document_type: str,
        budget: Budget,
        chunk_type: str = BUDGET_COMPONENT,
    ) -> IngestResponse:
        started = time.perf_counter()
        async with self._session_factory() as session, session.begin():
            existing_id = await self._store.find_document_id(session, source_path)
            if existing_id is not None:
                raise DuplicateDocumentError(existing_id)

            document = await self._store.add_document(
                session,
                source_path=source_path,
                document_type=document_type,
                metadata={
                    "budget_id": budget.budget_id,
                    "client_sector": budget.client_metadata.sector,
                    "main_technology": budget.main_technology,
                    "year": budget.year,
                },
            )
            chunks = self._chunker.chunk([budget])
            embedded = await asyncio.to_thread(self._embedder.embed_many, chunks)
            self._store.add_chunks(
                session, document_id=document.id, chunks=embedded, chunk_type=chunk_type
            )

        response = IngestResponse(
            document_id=document.id,
            chunks_created=len(embedded),
            embedding_dimension=len(embedded[0].embedding) if embedded else 0,
            ingestion_time_ms=round((time.perf_counter() - started) * 1000),
        )
        logger.info(
            "rag_ingest_persisted", source_path=source_path, **response.model_dump()
        )
        return response
