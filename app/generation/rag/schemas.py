"""Modelos Pydantic del pipeline de embeddings.

Entrada: el presupuesto histórico normalizado (un presupuesto con su lista de
componentes, `data/budgets_sample.json`). Salida: chunks listos para embeber
y, ya embebidos, sus vectores y estadísticas.

`Sector` y `Complexity` son Literal cerrados: un error de tipeo o un sector
inesperado falla fuerte en la validación en lugar de colarse en la metadata.

Portado de app/generation/rag/schemas.py del curso (session_07_live).
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.foundation.llm.metrics import LLMCallMetrics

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


# --- Sesión 9: comprensión de la consulta -------------------------------------

Scale = Literal["pilot", "small", "medium", "large"]


class EstimationQuery(BaseModel):
    """Brief estructurado que se extrae de la transcripción de una reunión.

    Una transcripción no es una consulta: está llena de digresiones. Se extrae
    solo lo que orienta la búsqueda (qué construir, con qué, bajo qué
    restricciones). Los campos de texto se componen en la consulta que se
    embebe (`compose_search_text`); `sector` usa los mismos valores que la
    metadata del corpus, así sirve directo como filtro del retriever.

    Diferencias con el curso: `features` (el curso no lo tiene; sin él, las
    funcionalidades pedidas se pierden al componer la consulta) y `sector`
    cerrado al Literal del corpus en lugar de texto libre.
    """

    function: str = Field(
        min_length=1,
        max_length=200,
        description="What the product is, in 3-8 words of technical English.",
    )
    features: list[str] = Field(
        default_factory=list,
        description="Functional capabilities requested, 2-6 words each, in English.",
    )
    technologies: list[str] = Field(
        default_factory=list,
        description="Technologies, services or integrations explicitly mentioned.",
    )
    sector: Sector | None = Field(
        default=None,
        description="Client sector, only if the meeting makes it clear; else null.",
    )
    scale: Scale | None = Field(
        default=None, description="Project scale, only if inferable; else null."
    )
    country: str | None = Field(
        default=None, description="Geographic scope if mentioned."
    )
    regulations: list[str] = Field(
        default_factory=list,
        description="Regulatory frameworks mentioned (GDPR, PSD2, HIPAA...).",
    )
    constraints: list[str] = Field(
        default_factory=list,
        description="Non-negotiable requirements: deadlines, budget, mandatory integrations.",
    )


# --- Sesión 9: retrieval con umbral, filtros y soft-fail -----------------------


class RetrievalFilters(BaseModel):
    """Filtros estructurales sobre la metadata: acotan el espacio ANTES del ranking.

    `None` (o lista vacía) en un eje = no filtrar por ese eje.
    """

    sectors: list[Sector] | None = None
    chunk_types: list[str] | None = Field(
        default=None, description="Ej. ['historical_task'] para buscar solo tareas."
    )
    year_min: int | None = Field(default=None, ge=2000, le=2100)
    year_max: int | None = Field(default=None, ge=2000, le=2100)

    @classmethod
    def from_query(
        cls, query: EstimationQuery, chunk_types: list[str] | None = None
    ) -> "RetrievalFilters":
        """Los filtros que se derivan del brief: hoy, el sector si se pudo extraer."""
        return cls(
            sectors=[query.sector] if query.sector else None, chunk_types=chunk_types
        )


class RetrievalRequest(BaseModel):
    """Body de POST /api/v1/retrieval/search.

    `top_k` y `distance_threshold` en null usan RAG_TOP_K y
    RAG_DISTANCE_THRESHOLD del .env (los valores calibrados).
    """

    query: str = Field(min_length=3, max_length=2000, description="Texto a buscar.")
    top_k: int | None = Field(default=None, ge=1, le=50)
    distance_threshold: float | None = Field(
        default=None, gt=0.0, le=2.0, description="Distancia coseno máxima (estricta)."
    )
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)


class RetrievedChunk(BaseModel):
    """Un chunk que pasó filtros y umbral. `id` es el que se cita como fuente."""

    id: int
    document_id: int
    chunk_type: str
    content: str
    distance: float = Field(description="Distancia coseno: más chica = más parecido.")
    budget_id: str | None = None
    sector: str | None = None
    year: int | None = None
    module: str | None = None
    estimated_hours: int | None = None
    budget_total_hours: int | None = Field(
        default=None, description="Horas totales del presupuesto padre."
    )
    budget_components: int | None = Field(
        default=None, description="Componentes/tareas del presupuesto padre."
    )
    metadata: dict


class RetrievalResult(BaseModel):
    """Salida de la etapa de retrieval.

    Soft-fail: si nada pasa el umbral, `chunks` viene vacío y `low_confidence`
    en true. Es un resultado válido (200), no un error: quien llama decide no
    generar en lugar de fundamentar sobre basura.
    """

    chunks: list[RetrievedChunk]
    low_confidence: bool
    top_k: int
    distance_threshold: float
    filters: RetrievalFilters
    candidates_evaluated: int = Field(
        ge=0, description="Chunks que cumplen los filtros, antes del ranking."
    )
    discarded_by_threshold: int = Field(
        ge=0, description="Del top-k, cuántos quedaron afuera por el umbral."
    )
    nearest_distance: float | None = Field(
        default=None,
        description="Distancia del más cercano aunque no pase el umbral: "
        "con low_confidence, dice por cuánto no llegó.",
    )
    search_time_ms: int = Field(ge=0)


# --- Sesión 9: generación fundamentada -----------------------------------------

Confidence = Literal["high", "medium", "low", "insufficient"]
Relevance = Literal["primary", "supporting", "tangential"]
Impact = Literal["high", "medium", "low"]


class SourceCitation(BaseModel):
    """Una fuente que respalda la estimación (un `<source id>` del contexto)."""

    source_id: int = Field(description="El atributo id de un <source> del contexto.")
    relevance: Relevance
    used_for: str = Field(description="Qué aportó esta fuente a la estimación.")


class Assumption(BaseModel):
    """Una parte de la estimación SIN respaldo en las fuentes: se declara, no se cita."""

    description: str
    impact: Impact
    rationale: str


class TaskItem(BaseModel):
    """Una tarea concreta dentro de un módulo, en días de ingeniería."""

    name: str
    description: str | None = None
    engineer_days: int = Field(ge=0)
    sources: list[int] = Field(
        default_factory=list, description="Ids de los <source> que respaldan la tarea."
    )


class WorkModule(BaseModel):
    """Un bloque funcional (Auth, Checkout, Frontend…) con sus tareas."""

    name: str
    description: str | None = None
    tasks: list[TaskItem] = Field(default_factory=list)

    @property
    def engineer_days(self) -> int:
        return sum(task.engineer_days for task in self.tasks)


class Estimate(BaseModel):
    """Estimación fundamentada en presupuestos históricos recuperados.

    Distinta del `EstimationResult` del CAG (euros, semanas, fases): acá la
    unidad es el día de ingeniería y cada número cita sus fuentes. Con
    `confidence="insufficient"`, los totales van en null y `modules` vacío
    (lo verifica `validation.check_coherence`).
    """

    total_engineer_days: int | None = Field(default=None, ge=0)
    duration_weeks: int | None = Field(default=None, ge=0)
    modules: list[WorkModule] = Field(default_factory=list)
    sources: list[SourceCitation] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    confidence: Confidence
    reasoning: str = Field(description="Cómo se derivó la estimación de las fuentes.")
    insufficient_context_explanation: str | None = None

    @property
    def tasks_engineer_days(self) -> int:
        return sum(module.engineer_days for module in self.modules)


# --- Sesión 9: pipeline y endpoints por etapa ----------------------------------

Transcript = Annotated[str, Field(min_length=100, max_length=50_000)]


class EstimateRequest(BaseModel):
    """`POST /api/v1/estimate/from-transcript`: la transcripción cruda."""

    transcript: Transcript


class RetrievalTrace(BaseModel):
    """Lo que hizo el retrieval, sin los chunks (esos van en `sources`)."""

    filters: RetrievalFilters
    candidates_evaluated: int
    retrieved: int
    discarded_by_threshold: int
    nearest_distance: float | None
    low_confidence: bool


class ContextTrace(BaseModel):
    """Qué entró al prompt: ids de las fuentes visibles y las recortadas."""

    source_ids: list[int]
    dropped_ids: list[int]
    budgets: int
    tokens: int


class EstimateTrace(BaseModel):
    """Por qué salió esta estimación: cada etapa con sus números.

    Sin la traza, una estimación «insufficient» o un total raro no se puede
    diagnosticar: ¿falló el brief, el retrieval, el recorte o la generación?
    """

    query: EstimationQuery
    reformulation_strategy: str
    search_text: str
    retrieval: RetrievalTrace
    context: ContextTrace | None = None
    llm_calls: list[LLMCallMetrics]
    cost_usd: float | None
    citation_retry: bool = False
    coherence_retry: bool = False
    unrepaired_citations: list[int] = Field(default_factory=list)
    declared_total: int | None = None
    stages_ms: dict[str, int]


class EstimateResponse(BaseModel):
    estimate: Estimate
    trace: EstimateTrace


class ReformulateRequest(BaseModel):
    transcript: Transcript


class ReformulateResult(BaseModel):
    query: EstimationQuery
    strategy: str
    search_text: str = Field(description="El texto que se embebe para el retrieval.")
    llm_call: LLMCallMetrics


class AssembleRequest(BaseModel):
    """Los chunks del retrieval (`/api/v1/retrieval/search`) → bloque de contexto."""

    chunks: list[RetrievedChunk] = Field(max_length=50)
    max_tokens: int | None = Field(default=None, ge=256, le=64_000)


class AssembleResult(BaseModel):
    context: str
    source_ids: list[int]
    dropped_ids: list[int]
    budgets: int
    tokens: int


class GenerateRequest(BaseModel):
    """Brief + chunks → estimación validada.

    Recibe los chunks, no el texto del contexto: el servidor vuelve a ensamblar
    (es puro y barato), así el contexto que ve el modelo y los ids contra los
    que se validan las citas salen siempre del mismo lugar.
    """

    query: EstimationQuery
    chunks: list[RetrievedChunk] = Field(min_length=1, max_length=50)
    max_tokens: int | None = Field(default=None, ge=256, le=64_000)


class GenerateResult(BaseModel):
    estimate: Estimate
    context: ContextTrace
    llm_calls: list[LLMCallMetrics]
    citation_retry: bool
    coherence_retry: bool
    unrepaired_citations: list[int]
    declared_total: int | None
