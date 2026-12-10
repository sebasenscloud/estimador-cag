"""Acceso a datos del vector store (async).

El store NUNCA abre ni commitea sesiones: la sesión es de quien llama
(el servicio de ingesta, el retriever). Así una ingesta entera (chequeo de
duplicado, fila del documento, filas de chunks) cabe en UNA transacción, y
una falla en cualquier punto deshace todo.

Portado de app/generation/rag/store/repository.py del curso.
"""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.generation.rag.schemas import EmbeddedChunk
from app.generation.rag.store.models import ChunkRow, DocumentRow

# El chunker estructural emite un chunk por componente del presupuesto.
BUDGET_COMPONENT = "budget_component"


class ChunkStore:
    async def find_document_id(
        self, session: AsyncSession, source_path: str
    ) -> int | None:
        """Id del documento ya ingerido desde `source_path`, o None (guarda del 409)."""
        statement = select(DocumentRow.id).where(DocumentRow.source_path == source_path)
        return (await session.execute(statement)).scalar_one_or_none()

    async def add_document(
        self,
        session: AsyncSession,
        *,
        source_path: str,
        document_type: str,
        metadata: dict,
    ) -> DocumentRow:
        """Inserta el documento y hace flush (asigna el id) SIN commitear."""
        document = DocumentRow(
            source_path=source_path, document_type=document_type, metadata_=metadata
        )
        session.add(document)
        await session.flush()
        return document

    def add_chunks(
        self, session: AsyncSession, *, document_id: int, chunks: list[EmbeddedChunk]
    ) -> None:
        """Todas las filas de chunks de una vez (add_all), sin commitear."""
        session.add_all(
            ChunkRow(
                document_id=document_id,
                chunk_type=BUDGET_COMPONENT,
                content=chunk.text,
                embedding=chunk.embedding,
                metadata_={**chunk.metadata, "chunk_id": chunk.chunk_id},
            )
            for chunk in chunks
        )
