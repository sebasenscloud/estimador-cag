"""Generación fundamentada (Sesión 9): brief + contexto ensamblado → `Estimate`.

Una sola llamada al LLM con Instructor (`Estimate` como response_model). Las
reglas de fundamentación viven en el prompt versionado
(`prompts/rag_generation/v1`): solo las fuentes, citar cada tarea, nunca
inventar ids, supuestos explícitos y `confidence="insufficient"` cuando el
contexto no alcanza.

Lo que el prompt no puede garantizar (que las citas existan, que
«insuficiente» venga sin números, que el total sume) lo verifica
`validation.py` después; el orquestador decide si reintenta con `feedback`.

Basado en generate_estimate de app/generation/rag/estimator.py del curso.
"""

import structlog

from app.config import settings
from app.foundation.llm.wrapper import (
    InvalidLLMOutputError,
    LLMCall,
    LLMProviderError,
    generate_structured,
)
from app.foundation.prompts.loader import render_rag_generation_prompt
from app.generation.rag.errors import GenerationError
from app.generation.rag.schemas import Estimate, EstimationQuery

logger = structlog.get_logger()

PROMPT_VERSION = "v1"


def generate_estimate(
    query: EstimationQuery, context: str, *, feedback: str | None = None
) -> LLMCall[Estimate]:
    """Genera la estimación; `feedback` agrega una corrección para un reintento.

    Síncrona, como el wrapper: desde código async se llama con
    `asyncio.to_thread`.
    """
    system, user = render_rag_generation_prompt(
        query, context, feedback=feedback, version=PROMPT_VERSION
    )
    try:
        call = generate_structured(
            system,
            user,
            Estimate,
            purpose="rag_generation",
            model=settings.generation_model or None,
            max_tokens=settings.rag_generation_max_tokens,
        )
    except (InvalidLLMOutputError, LLMProviderError) as error:
        logger.error(
            "rag_generation_failed",
            error_type=type(error).__name__,
            error=str(error)[:200],
        )
        raise GenerationError("Falló la generación de la estimación.") from error
    logger.info(
        "rag_estimate_generated",
        prompt_version=PROMPT_VERSION,
        confidence=call.result.confidence,
        modules=len(call.result.modules),
        total_engineer_days=call.result.total_engineer_days,
        retry=feedback is not None,
    )
    return call
