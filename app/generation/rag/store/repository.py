"""Acceso a datos del vector store (async).

El store NUNCA abre ni commitea sesiones: la sesión es de quien llama
(el servicio de ingesta, el retriever). Así una ingesta entera (chequeo de
duplicado, fila del documento, filas de chunks) cabe en UNA transacción, y
una falla en cualquier punto deshace todo.

Portado de app/generation/rag/store/repository.py del curso.
"""

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import Integer, Row, cast, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.generation.rag.schemas import EmbeddedChunk, RetrievalFilters
from app.generation.rag.store.models import EMBEDDING_DIMENSION, ChunkRow, DocumentRow

# El chunker estructural emite un chunk por componente del presupuesto.
BUDGET_COMPONENT = "budget_component"
# Corpus por tareas de la Sesión 9 (scripts/build_task_corpus.py).
HISTORICAL_TASK = "historical_task"


PRECISIONS = ("vector", "halfvec")


def distance_expression(query_vector: list[float], precision: str):
    """Distancia coseno sobre la columna (vector) o sobre su cast a halfvec."""
    if precision == "halfvec":
        column = cast(ChunkRow.embedding, HALFVEC(EMBEDDING_DIMENSION))
        return column.cosine_distance(cast(query_vector, HALFVEC(EMBEDDING_DIMENSION)))
    if precision != "vector":
        raise ValueError(f"precisión desconocida {precision!r}; usá {PRECISIONS}")
    return ChunkRow.embedding.cosine_distance(query_vector)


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
        self,
        session: AsyncSession,
        *,
        document_id: int,
        chunks: list[EmbeddedChunk],
        chunk_type: str = BUDGET_COMPONENT,
    ) -> None:
        """Todas las filas de chunks de una vez (add_all), sin commitear.

        `chunk_type` se graba en cada fila: es la columna indexada por la que
        se filtra después (componentes de la Sesión 8 vs tareas de la 9).
        """
        session.add_all(
            ChunkRow(
                document_id=document_id,
                chunk_type=chunk_type,
                content=chunk.text,
                embedding=chunk.embedding,
                metadata_={**chunk.metadata, "chunk_id": chunk.chunk_id},
            )
            for chunk in chunks
        )

    async def search(
        self,
        session: AsyncSession,
        *,
        query_vector: list[float],
        k: int,
        precision: str | None = None,
    ) -> list[Row]:
        """Los k chunks más cercanos por distancia coseno (operador `<=>`).

        Sin índice vectorial: Postgres hace un sequential scan y compara la
        consulta contra TODOS los chunks. Es la línea de base del vivo.

        Coseno y no L2 ni producto interno: los embeddings de OpenAI vienen
        normalizados, así que el ranking sería equivalente, pero coseno es la
        convención en RAG y, sobre todo, coincide con la operator class
        `vector_cosine_ops` del índice HNSW del vivo. Si el operador de la
        consulta no coincide con el del índice, Postgres ignora el índice sin
        avisar y vuelve al sequential scan.

        `precision` (o RAG_SEARCH_PRECISION): con "halfvec" se ordena por la
        expresión casteada `embedding::halfvec(1536)`, que es la que indexa el
        índice halfvec (vivo, bloque 4). Un índice de expresión solo lo usan las
        consultas con LA MISMA expresión.
        """
        distance = distance_expression(
            query_vector, precision or settings.rag_search_precision
        )
        statement = (
            select(
                ChunkRow.id,
                ChunkRow.document_id,
                ChunkRow.chunk_type,
                ChunkRow.content,
                ChunkRow.metadata_,
                distance.label("distance"),
            )
            .order_by(distance)
            .limit(k)
        )
        return list((await session.execute(statement)).all())

    async def search_filtered(
        self,
        session: AsyncSession,
        *,
        query_vector: list[float],
        top_k: int,
        filters: RetrievalFilters,
        precision: str | None = None,
    ) -> tuple[list[Row], int]:
        """Top-k por distancia coseno DENTRO de los filtros estructurales (Sesión 9).

        Devuelve `(filas, candidatos)`: las k más cercanas que cumplen los
        filtros, ordenadas, y cuántos chunks cumplen los filtros en total.

        El umbral de distancia NO va acá, a propósito. Con los iterative scans
        de pgvector 1.0 (`hnsw.iterative_scan = strict_order`), un
        `WHERE distance < τ` que deja pasar menos de k filas hace que el índice
        siga buscando hasta `hnsw.max_scan_tuples` (20.000): medido con
        pgvector-health, 300–2500 ms contra 2–13 ms. Por eso el retriever
        aplica el umbral DESPUÉS del LIMIT (mismo plan que
        `SELECT * FROM (... LIMIT k) top WHERE distance < τ`).

        Los filtros de metadata SÍ van en el WHERE: para eso existen los
        iterative scans (que el índice siga hasta juntar k filas que cumplan).
        - sector: `metadata @> '{"client_sector": ...}'`, que puede usar el
          índice GIN `ix_chunks_metadata_gin` (un `->>` no lo usa).
        - chunk_type: columna con índice B-tree.
        - año: rango sobre `metadata->>'year'` (sin índice; pocas filas).
        """
        conditions = []
        if filters.sectors:
            conditions.append(
                or_(
                    *(
                        ChunkRow.metadata_.contains({"client_sector": s})
                        for s in filters.sectors
                    )
                )
            )
        if filters.chunk_types:
            conditions.append(ChunkRow.chunk_type.in_(filters.chunk_types))
        year = cast(ChunkRow.metadata_["year"].astext, Integer)
        if filters.year_min is not None:
            conditions.append(year >= filters.year_min)
        if filters.year_max is not None:
            conditions.append(year <= filters.year_max)

        candidates = (
            await session.execute(
                select(func.count()).select_from(ChunkRow).where(*conditions)
            )
        ).scalar_one()

        distance = distance_expression(
            query_vector, precision or settings.rag_search_precision
        )
        statement = (
            select(
                ChunkRow.id,
                ChunkRow.document_id,
                ChunkRow.chunk_type,
                ChunkRow.content,
                ChunkRow.metadata_,
                distance.label("distance"),
            )
            .where(*conditions)
            .order_by(distance)
            .limit(top_k)
        )
        return list((await session.execute(statement)).all()), int(candidates)

    async def budget_totals(
        self, session: AsyncSession, document_ids: list[int]
    ) -> dict[int, tuple[int, int]]:
        """Totales del presupuesto padre: `{document_id: (componentes, horas)}`.

        Un chunk es un componente suelto («Cart and checkout · 140 h») y pierde
        la escala del proyecto (diagnóstico, fallo 5). Se reconstruye sumando
        los chunks del mismo documento: un documento = un presupuesto, así que
        no hace falta reingerir nada para tenerlo.
        """
        if not document_ids:
            return {}
        hours = cast(ChunkRow.metadata_["estimated_hours"].astext, Integer)
        statement = (
            select(
                ChunkRow.document_id, func.count(), func.coalesce(func.sum(hours), 0)
            )
            .where(ChunkRow.document_id.in_(document_ids))
            .group_by(ChunkRow.document_id)
        )
        return {
            document_id: (int(components), int(total))
            for document_id, components, total in (
                await session.execute(statement)
            ).all()
        }
