"""HNSW_EF_SEARCH y RAG_SEARCH_PRECISION (Sesión 8, vivo bloque 4). Sin base."""

import pytest
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from app.config import Settings, settings
from app.foundation.persistence import database
from app.generation.rag.store.repository import distance_expression


def sql_of(expression) -> str:
    return str(expression.compile(dialect=postgresql.dialect()))


def test_vector_precision_orders_by_the_column():
    assert sql_of(distance_expression([0.1] * 1536, "vector")) == (
        "chunks.embedding <=> %(embedding_1)s"
    )


def test_halfvec_precision_orders_by_the_casted_expression():
    """Tiene que ser LA MISMA expresión que indexa el índice halfvec."""
    compiled = sql_of(distance_expression([0.1] * 1536, "halfvec"))

    assert "CAST(chunks.embedding AS HALFVEC(1536))" in compiled
    assert "<=>" in compiled


def test_unknown_precision_is_rejected():
    with pytest.raises(ValueError, match="precisión"):
        distance_expression([0.1], "float8")
    with pytest.raises(ValidationError):
        Settings(rag_search_precision="float8")


def test_ef_search_is_sent_only_when_configured(monkeypatch):
    monkeypatch.setattr(settings, "hnsw_ef_search", None)
    assert database.server_settings() == {}

    monkeypatch.setattr(settings, "hnsw_ef_search", 80)
    assert database.server_settings() == {"hnsw.ef_search": "80"}


@pytest.mark.parametrize("value", ["", None])
def test_empty_ef_search_means_pgvector_default(value):
    assert Settings(hnsw_ef_search=value).hnsw_ef_search is None
