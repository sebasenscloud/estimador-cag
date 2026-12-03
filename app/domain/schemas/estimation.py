from datetime import datetime
from enum import Enum
from typing import Any, Literal

import structlog
from pydantic import BaseModel, Field, model_validator

from app.domain.schemas.critic import BossTrace
from app.foundation.llm.metrics import LLMCallMetrics
from app.generation.conversation.models import MetadataChange, ProjectMetadata

# Debajo de esta confianza, el modelo tiene que declarar que no puede estimar.
LOW_CONFIDENCE_PCT = 40
OUT_OF_SCOPE_PREFIX = "Out of scope:"


logger = structlog.get_logger()


class ProjectType(str, Enum):
    MOBILE_APP = "mobile_app"
    WEB_SAAS = "web_saas"
    INTERNAL_TOOL = "internal_tool"
    DATA_PIPELINE = "data_pipeline"


class DetailLevel(str, Enum):
    SUMMARY = "summary"
    MEDIUM = "medium"
    DETAILED = "detailed"


class OutputFormat(str, Enum):
    PHASES_TABLE = "phases_table"
    LINE_ITEMS = "line_items"
    NARRATIVE = "narrative"


class EstimationRequest(BaseModel):
    description: str = Field(min_length=20, max_length=2000)
    project_type: ProjectType
    detail_level: DetailLevel
    output_format: OutputFormat


class Phase(BaseModel):
    """Una fase del proyecto. Las fases son secuenciales."""

    name: str = Field(description="Nombre corto de la fase, ej. 'Discovery'.")
    description: str = Field(
        description="Qué se hace en esta fase, en una o dos frases."
    )
    duration_weeks: int = Field(ge=1, description="Duración de la fase en semanas.")
    cost_eur: int = Field(ge=0, description="Costo de la fase en euros.")
    confidence_pct: int = Field(
        ge=0, le=100, description="Confianza en la estimación de esta fase (0-100)."
    )


class EstimationResult(BaseModel):
    """Estimación estructurada que devuelve el LLM.

    El orden de los campos importa: el modelo genera primero el resumen y las
    fases, y recién después los totales.

    Los totales se CALCULAN en código como la suma de las fases (política FIX,
    no RETRY). Antes, si no cerraban, Instructor le pedía al modelo rehacer la
    respuesta entera: en el stress test de la Sesión 6, 10 de 20 turnos
    tuvieron reintentos que duplicaban tokens, costo y latencia. La aritmética
    determinista no es trabajo del LLM. Si el modelo se había equivocado, queda
    el log `totals_recomputed`.
    """

    summary: str = Field(description="Resumen del proyecto y del enfoque, 2-3 frases.")
    phases: list[Phase] = Field(min_length=1, description="Fases en orden.")
    total_duration_weeks: int = Field(
        ge=1,
        description="Suma de duration_weeks de todas las fases (se recalcula en código).",
    )
    total_cost_eur: int = Field(
        ge=0,
        description="Suma de cost_eur de todas las fases (se recalcula en código).",
    )
    confidence_pct: int = Field(
        ge=0, le=100, description="Confianza global en la estimación (0-100)."
    )

    @model_validator(mode="after")
    def totals_from_phases(self) -> "EstimationResult":
        """Guardrail FIX: los totales son la suma de las fases, siempre."""
        weeks = sum(phase.duration_weeks for phase in self.phases)
        cost = sum(phase.cost_eur for phase in self.phases)
        if (weeks, cost) != (self.total_duration_weeks, self.total_cost_eur):
            logger.info(
                "totals_recomputed",
                model_weeks=self.total_duration_weeks,
                phases_weeks=weeks,
                model_cost_eur=self.total_cost_eur,
                phases_cost_eur=cost,
            )
            self.total_duration_weeks = weeks
            self.total_cost_eur = cost
        return self

    @model_validator(mode="after")
    def low_confidence_requires_out_of_scope(self) -> "EstimationResult":
        # Guardrail FIX · RETRY: si el error salta, Instructor se lo reenvía al
        # modelo para que declare explícitamente que no puede estimar.
        if self.confidence_pct < LOW_CONFIDENCE_PCT and not self.is_out_of_scope:
            raise ValueError(
                f"confidence_pct es {self.confidence_pct}, menor a "
                f"{LOW_CONFIDENCE_PCT}. Con confianza tan baja, summary tiene que "
                f"empezar con '{OUT_OF_SCOPE_PREFIX}' y explicar el motivo."
            )
        return self

    @property
    def is_out_of_scope(self) -> bool:
        return self.summary.startswith(OUT_OF_SCOPE_PREFIX)


class EstimationResponse(BaseModel):
    result: EstimationResult
    prompt_version: str
    cached: bool


class AttachmentInfo(BaseModel):
    filename: str
    strategy: str  # local_text (camino B) o multimodal (camino A)
    tool: str  # pypdf, pymupdf, python-docx, multimodal_inline, multimodal_files_api
    reason: str  # por qué el router eligió esa herramienta
    extracted_chars: int
    truncated: bool
    warning: str | None = None


class TurnObservation(BaseModel):
    """Telemetría de un turno de sesión (stress test de la Sesión 6).

    Viaja en la respuesta para que el runner la lea del JSON, sin parsear logs.
    Cuenta "cuánto contexto se tragó el modelo" y qué quedó en la memoria.

    - tokens_in / tokens_out / latency_ms: de las llamadas de estimación del
      turno (en ACB, la suma de las rondas del actor). Es el mejor proxy del
      tamaño del contexto: system + historial + turno + texto de adjuntos.
    - cost_usd: TODAS las llamadas del turno (estimación, metadata, resumen,
      crítico...): lo que cuesta el turno de verdad. None si algún modelo no
      tiene precio conocido.
    """

    turn_index: int = Field(ge=1)
    session_id: str
    enriched_transcript_chars: int = Field(ge=0)
    attachments_total_chars: int = Field(ge=0)
    messages_in_window: int = Field(ge=0)
    anchors_count: int = Field(ge=0)
    summary_chars: int = Field(ge=0)
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    cost_usd: float | None = None
    latency_ms: int = Field(ge=0)
    llm_calls: int = Field(ge=0)
    # Reintentos por validación en las llamadas de estimación del turno.
    validation_retries: int = Field(default=0, ge=0)
    last_resolved_tier: str | None = None


class SessionEstimationResponse(BaseModel):
    session_id: str
    history_turns: int
    result: EstimationResult
    project_metadata: ProjectMetadata
    prompt_version: str
    attachments: list[AttachmentInfo]
    # Una entrada por llamada al LLM del turno (estimación y extracción de metadata).
    llm_calls: list[LLMCallMetrics] = []
    # Qué hechos de project_metadata cambiaron en este turno y de dónde salieron.
    metadata_changes: list[MetadataChange] = []
    # Reglas que anclaron este turno (no sale del historial); vacía si no es ancla.
    anchor_rules: list[str] = []
    # En modo llm, por qué el clasificador ancló (o no) el turno.
    anchor_reason: str | None = None
    # Audiencia resuelta para este turno y la regla que la eligió.
    tier: str = "default"
    tier_rule: str = "default"
    # Solo en /estimate-acb: rondas del crítico y decisión final del Boss.
    acb: BossTrace | None = None
    observation: TurnObservation | None = None


class SessionDebugInfo(BaseModel):
    """Respuesta de GET /sessions/{id}: cómo está la memoria de la sesión."""

    session_id: str
    created_at: datetime
    total_turns: int  # turnos completados desde que se creó la sesión
    window_turns: int  # turnos que hoy están dentro de la ventana deslizante
    max_turns: int  # tamaño de la ventana
    message_count: int  # mensajes user/assistant que viajan al LLM (sin el system)
    anchors_count: int
    summary_chars: int
    # Texto del resumen acumulado: lo usa MemoryDriftMetric del stress test.
    summary: str = ""
    last_resolved_tier: str | None
    last_tier_rule: str | None
    project_metadata: ProjectMetadata
    # Historia completa de la memoria: cada hecho con el turno y el origen.
    metadata_log: list[MetadataChange]
    last_llm_calls: list[LLMCallMetrics]


class EstimationStreamEvent(BaseModel):
    """Una línea del stream NDJSON de POST /api/v1/estimate/stream.

    - partial: `partial` trae el EstimationResult a medio generar (sin validar).
    - final:   `response` trae la respuesta completa y validada.
    - error:   `detail` explica qué falló (el stream ya empezó, no hay status HTTP).
    """

    type: Literal["partial", "final", "error"]
    partial: dict[str, Any] | None = None
    response: EstimationResponse | None = None
    detail: str | None = None


# Nombres legibles para mostrar en el formulario y usar en el prompt.
PROJECT_TYPE_LABELS = {
    ProjectType.MOBILE_APP: "Aplicación móvil",
    ProjectType.WEB_SAAS: "SaaS web",
    ProjectType.INTERNAL_TOOL: "Herramienta interna",
    ProjectType.DATA_PIPELINE: "Pipeline de datos",
}

DETAIL_LEVEL_LABELS = {
    DetailLevel.SUMMARY: "Resumen",
    DetailLevel.MEDIUM: "Intermedio",
    DetailLevel.DETAILED: "Detallado",
}

OUTPUT_FORMAT_LABELS = {
    OutputFormat.PHASES_TABLE: "Tabla por fases",
    OutputFormat.LINE_ITEMS: "Lista de ítems",
    OutputFormat.NARRATIVE: "Narrativa",
}
