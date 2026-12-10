"""Esquema del vector store (Sesión 8, pasos 2 y 3). Sin Postgres: la CI no
tiene base, así que se revisan los modelos y el SQL que genera la migración en
modo offline (alembic upgrade --sql)."""

import io
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from alembic.config import Config
from pgvector.sqlalchemy import Vector

from alembic import command
from app.foundation.persistence.database import Base
from app.generation.rag.store.models import EMBEDDING_DIMENSION, ChunkRow, DocumentRow

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def migration_sql() -> str:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    out = io.StringIO()
    with redirect_stdout(out):
        command.upgrade(config, "head", sql=True)
    return out.getvalue()


def test_two_tables_registered_in_the_metadata():
    assert {"documents", "chunks"} <= set(Base.metadata.tables)


def test_column_names_follow_the_exercise():
    assert set(DocumentRow.__table__.columns.keys()) == {
        "id",
        "source_path",
        "document_type",
        "ingested_at",
        "metadata",
    }
    assert set(ChunkRow.__table__.columns.keys()) == {
        "id",
        "document_id",
        "chunk_type",
        "content",
        "embedding",
        "metadata",
        "created_at",
    }


def test_embedding_is_a_nullable_1536_vector():
    column = ChunkRow.__table__.c.embedding

    assert isinstance(column.type, Vector)
    assert column.type.dim == EMBEDDING_DIMENSION == 1536
    assert column.nullable


def test_chunks_cascade_when_their_document_is_deleted():
    (fk,) = ChunkRow.__table__.c.document_id.foreign_keys

    assert fk.column.table.name == "documents"
    assert fk.ondelete == "CASCADE"


def test_migration_enables_vector_and_creates_the_schema(migration_sql):
    assert "CREATE EXTENSION IF NOT EXISTS vector" in migration_sql
    assert "CREATE TABLE documents" in migration_sql
    assert "embedding VECTOR(1536)" in migration_sql
    assert "ON DELETE CASCADE" in migration_sql
    assert "USING gin (metadata)" in migration_sql


def test_migration_has_no_vector_index_on_purpose(migration_sql):
    """Sin HNSW ni IVFFlat: el sequential scan es la línea de base del vivo."""
    lowered = migration_sql.lower()
    assert "hnsw" not in lowered
    assert "ivfflat" not in lowered
