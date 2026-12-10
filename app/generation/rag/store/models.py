"""Modelos ORM del vector store: dos tablas, uno a muchos.

- documents: una fila por fuente ingerida (un presupuesto histórico). Guarda
  la procedencia: de dónde vino (`source_path`), qué es, cuándo entró y su
  metadata de documento.
- chunks: N filas por documento, cada una con su texto embebible y su vector
  de 1536 dimensiones. `ON DELETE CASCADE`: borrar un presupuesto borra sus
  chunks (integridad referencial en vez de metadata duplicada en cada fila).

Decisiones (justificadas en el README):
- `metadata` JSONB en las dos tablas: lo estable va en columnas tipadas
  (tipo de documento, tipo de chunk, fechas); lo variable que el chunker
  enriquece (sector, tecnologías, horas) va en JSONB, consultable por claves
  arbitrarias con el índice GIN sin migrar el esquema.
- `vector(1536)`: la dimensión de text-embedding-3-small. Fija a propósito:
  cambiarla implica re-embeber todo el corpus.
- `embedding` nullable: deja la puerta abierta a rellenarlo después (ingesta
  asíncrona). En este ejercicio chunk y embedding entran juntos.
- Sin índice vectorial: deliberado. El sequential scan es la línea de base
  contra la que el vivo mide el índice HNSW.

`metadata` es un nombre reservado en la clase declarativa de SQLAlchemy, por
eso el atributo Python es `metadata_` y la columna se llama `metadata`.

Columnas con los nombres del enunciado del ejercicio de la Sesión 8.
"""

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.foundation.persistence.database import Base

EMBEDDING_DIMENSION = 1536


class DocumentRow(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_path: Mapped[str] = mapped_column(Text, index=True)
    document_type: Mapped[str] = mapped_column(String(50))
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    metadata_: Mapped[dict] = mapped_column("metadata", JSONB, server_default="{}")

    chunks: Mapped[list["ChunkRow"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class ChunkRow(Base):
    __tablename__ = "chunks"
    # GIN sobre el JSONB: consultas por claves arbitrarias de la metadata.
    __table_args__ = (
        Index("ix_chunks_metadata_gin", "metadata", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    chunk_type: Mapped[str] = mapped_column(String(50), index=True)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIMENSION))
    metadata_: Mapped[dict] = mapped_column("metadata", JSONB, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    document: Mapped[DocumentRow] = relationship(back_populates="chunks")
