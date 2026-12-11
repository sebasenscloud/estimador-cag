"""Comprensión de la consulta (Sesión 9): transcripción cruda → brief estructurado.

Una transcripción no es una consulta. Embeber 3000 caracteres de reunión da un
vector que promedia varias intenciones y la charla: en el diagnóstico
(`arquitectura-actual.md`, fallo 1) las distancias se comprimieron y los
primeros resultados fueron tareas de «Discovery & requirements», no del
producto. Esta etapa extrae un `EstimationQuery` y compone con él una
consulta corta, en inglés técnico, alineada con el corpus.

Técnica: extracción estructurada (la que elige el curso). A diferencia de
reescribir el texto o de HyDE, deja un artefacto inspeccionable (el JSON) y
sus campos categóricos (`sector`) sirven como filtros del retriever.

Política de fallo, en dos escalones:

1. Extracción estructurada con Instructor (valida y reintenta con el error).
2. Si falla: fallback a reescritura libre en una oración (peor, pero mejor que
   la transcripción cruda). Se registra `reformulation_fallback` para medir
   cuántas veces pasa: el curso marca más de un 5% como señal de un problema
   con el prompt o el schema.
3. Si también falla: `ReformulationError` (la capa HTTP lo traduce a 502).

El prompt está versionado aparte (`prompts/query_reformulation/v1`): editarlo
para arreglar un caso puede romper otros, así que cada cambio es una versión
nueva que se compara contra la anterior.

Basado en app/generation/rag/query_reformulator.py del curso (session_09_live).
"""

from dataclasses import dataclass
from typing import Literal, get_args

import structlog

from app.config import settings
from app.foundation.llm.metrics import LLMCallMetrics
from app.foundation.llm.wrapper import (
    InvalidLLMOutputError,
    LLMProviderError,
    generate_structured,
    generate_text,
)
from app.foundation.prompts.loader import (
    render_query_reformulation_prompt,
    render_query_rewrite_prompt,
)
from app.generation.rag.errors import ReformulationError
from app.generation.rag.schemas import EstimationQuery, Sector

logger = structlog.get_logger()

PROMPT_VERSION = "v1"
SECTORS = list(get_args(Sector))
# La reescritura del fallback es una oración: no hace falta más.
REWRITE_MAX_TOKENS = 200

Strategy = Literal["structured", "rewrite_fallback"]


@dataclass(frozen=True)
class Reformulation:
    """El brief, qué camino lo produjo y las métricas de la llamada que sirvió."""

    query: EstimationQuery
    strategy: Strategy
    metrics: LLMCallMetrics

    @property
    def search_text(self) -> str:
        return compose_search_text(self.query)


def reformulate_query(transcript: str) -> Reformulation:
    """Destila la transcripción en un `EstimationQuery`.

    Síncrona, como el wrapper: quien la llame desde un endpoint async la manda
    a un hilo (`asyncio.to_thread`).
    """
    model = settings.reformulation_model or None
    try:
        call = generate_structured(
            render_query_reformulation_prompt(SECTORS, version=PROMPT_VERSION),
            transcript,
            EstimationQuery,
            purpose="query_reformulation",
            model=model,
        )
    except (InvalidLLMOutputError, LLMProviderError) as error:
        logger.warning(
            "reformulation_fallback",
            reason="structured_extraction_failed",
            error_type=type(error).__name__,
            error=str(error)[:200],
        )
    else:
        logger.info(
            "query_reformulated",
            strategy="structured",
            prompt_version=PROMPT_VERSION,
            sector=call.result.sector,
            features=len(call.result.features),
            technologies=len(call.result.technologies),
        )
        return Reformulation(
            query=call.result, strategy="structured", metrics=call.metrics
        )

    return _rewrite_fallback(transcript, model)


def _rewrite_fallback(transcript: str, model: str | None) -> Reformulation:
    """Segundo escalón: una oración libre, sin estructura (sin filtros posibles)."""
    messages = [
        {"role": "system", "content": render_query_rewrite_prompt(PROMPT_VERSION)},
        {"role": "user", "content": transcript},
    ]
    try:
        call = generate_text(
            messages,
            purpose="query_rewrite_fallback",
            model=model,
            max_tokens=REWRITE_MAX_TOKENS,
        )
    except LLMProviderError as error:
        raise ReformulationError("Falló la reformulación de la consulta.") from error

    rewritten = call.result.strip().strip('"')
    if not rewritten:
        raise ReformulationError(
            "El fallback de reescritura devolvió una consulta vacía."
        )
    logger.info("query_reformulated", strategy="rewrite_fallback", chars=len(rewritten))
    return Reformulation(
        query=EstimationQuery(function=rewritten[:200]),
        strategy="rewrite_fallback",
        metrics=call.metrics,
    )


def compose_search_text(query: EstimationQuery) -> str:
    """Compone el texto corto que se embebe a partir del brief.

    Ej.: "Online store for a gourmet food shop. Features: product catalog, card
    payment checkout, loyalty points program. For the ecommerce sector."
    Los campos vacíos se omiten. Quedan afuera `scale`, `country` y
    `constraints`: no aparecen en los chunks del corpus y solo diluyen el vector
    (medido con scripts/compare_reformulation_s09.py). Siguen en el brief para
    la generación, que sí los necesita.
    """
    parts = [query.function.strip().rstrip(".")]
    if query.features:
        parts.append("Features: " + ", ".join(query.features))
    if query.technologies:
        parts.append("Tech stack: " + ", ".join(query.technologies))
    if query.sector:
        parts.append(f"For the {query.sector} sector")
    if query.regulations:
        parts.append("Compliant with " + ", ".join(query.regulations))
    return ". ".join(part for part in parts if part) + "."
