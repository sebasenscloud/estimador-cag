"""Modelos Pydantic del pipeline de embeddings.

Entrada: el presupuesto histórico normalizado (un presupuesto con su lista de
componentes, `data/budgets_sample.json`). Salida: chunks listos para embeber
y, ya embebidos, sus vectores y estadísticas.

`Sector` y `Complexity` son Literal cerrados: un error de tipeo o un sector
inesperado falla fuerte en la validación en lugar de colarse en la metadata.

Portado de app/generation/rag/schemas.py del curso (session_07_live).
"""

from typing import Literal

from pydantic import BaseModel, Field

Sector = Literal["finance", "ecommerce", "healthcare", "industrial"]
Complexity = Literal["low", "medium", "high"]


class ClientMetadata(BaseModel):
    """De quién es el presupuesto. Viaja como contexto filtrable, no se embebe."""

    name: str
    sector: Sector
    country: str


class BudgetComponent(BaseModel):
    """Una línea del presupuesto histórico."""

    component_id: str = Field(
        description="Id estable dentro del presupuesto, ej. 'AUTH-001'."
    )
    name: str
    description: str
    module: str | None = Field(
        default=None,
        description="Bloque funcional al que pertenece (ej. 'Checkout & Cart'). "
        "Lo usan las tareas del corpus de la Sesión 9; los presupuestos de la "
        "Sesión 8 no lo traen.",
    )
    tech_stack: list[str] = Field(default_factory=list)
    estimated_hours: int = Field(ge=0)
    complexity: Complexity
    dependencies: list[str] = Field(default_factory=list)


class Budget(BaseModel):
    budget_id: str = Field(description="Id estable, ej. 'BUD-2024-014'.")
    client_metadata: ClientMetadata
    project_summary: str
    main_technology: str
    year: int = Field(ge=2000, le=2100)
    total_estimated_hours: int = Field(ge=0)
    components: list[BudgetComponent] = Field(min_length=1)


class Chunk(BaseModel):
    """Un fragmento listo para embeber.

    `text` es lo que se manda a la API de embeddings; `metadata` son campos
    filtrables que viajan con el chunk pero NO se embeben.
    """

    chunk_id: str = Field(description="Id trazable: '{budget_id}::{component_id}'.")
    text: str
    metadata: dict = Field(default_factory=dict)
    token_count: int = Field(ge=0, description="Tokens de `text` (tiktoken).")


class EmbeddedChunk(Chunk):
    embedding: list[float] = Field(description="Vector denso (1536 dims en -3-small).")


class IngestRequest(BaseModel):
    """Body de POST /api/v1/embeddings/ingest (Sesión 8): UN presupuesto."""

    source_path: str = Field(
        min_length=1,
        max_length=500,
        description="De dónde viene el documento; identifica duplicados (409).",
    )
    document_type: str = Field(default="historical_budget", min_length=1, max_length=50)
    content: Budget = Field(description="El JSON completo del presupuesto.")
    chunk_type: str = Field(
        default="budget_component",
        min_length=1,
        max_length=50,
        pattern=r"^[a-z0-9_]+$",
        description="Tipo que se graba en cada chunk (columna filtrable). El "
        "default mantiene la Sesión 8; el corpus por tareas usa 'historical_task'.",
    )


class IngestResponse(BaseModel):
    """Respuesta 200: identificadores y métricas, ya no los vectores."""

    document_id: int
    chunks_created: int = Field(ge=0)
    embedding_dimension: int = Field(ge=0)
    ingestion_time_ms: int = Field(ge=0)


class SearchRequest(BaseModel):
    """Body de POST /api/v1/search."""

    query: str = Field(
        min_length=1, max_length=2000, description="Consulta en texto libre."
    )
    k: int = Field(
        default=5, ge=1, le=50, description="Cuántos chunks cercanos devolver."
    )


class SearchHit(BaseModel):
    """Un chunk del ranking. `chunk_id` es la clave de la base; el id trazable
    del corpus ('BUD-X::COMP-Y') viaja en `metadata.chunk_id`."""

    chunk_id: int
    document_id: int
    chunk_type: str
    content: str
    distance: float = Field(description="Distancia coseno: más chica = más parecido.")
    metadata: dict


class SearchResponse(BaseModel):
    query: str
    k: int
    search_time_ms: int = Field(ge=0)
    results: list[SearchHit]
