"""Propositional: un LLM descompone cada componente en proposiciones atómicas.

Cada proposición (un hecho, entendible por sí solo, con los pronombres
resueltos) es un chunk. Muy preciso para recuperar hechos puntuales, pero
caro: UNA llamada al LLM por componente. El costo se reporta.

Si la descomposición falla, el componente queda como un único chunk: una
falla nunca hace perder contenido en silencio.

Diferencia con el curso: el curso llama a gpt-4o-mini con el cliente de
OpenAI; acá va por nuestro wrapper (Instructor + LiteLLM), con el modelo de
PROPOSITIONAL_CHUNKER_MODEL (vacío = LLM_MODEL) y sus métricas de costo.

Portado de chunking/strategies/propositional.py del curso.
"""

import time

import structlog
from pydantic import BaseModel, Field

from app.config import settings
from app.foundation.llm.wrapper import (
    InvalidLLMOutputError,
    LLMProviderError,
    generate_structured,
)
from app.generation.rag.chunking.base import Chunker, count_tokens
from app.generation.rag.chunking.strategies._common import finish
from app.generation.rag.chunking.structural import (
    component_metadata,
    render_component_text,
)
from app.generation.rag.schemas import Budget, Chunk

logger = structlog.get_logger()

SYSTEM_PROMPT = (
    "Decompose the following content into clear, simple, self-contained "
    "propositions. Each proposition must:\n"
    "1. Express a single atomic fact.\n"
    "2. Be understandable on its own, without the surrounding text.\n"
    "3. Resolve pronouns and references to the explicit entity they refer to "
    "(e.g. replace 'it' with the component name).\n"
    "Return the list of propositions."
)


class Propositions(BaseModel):
    propositions: list[str] = Field(default_factory=list)


class PropositionalChunker(Chunker):
    strategy_name = "propositional"

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        began = time.perf_counter()
        chunks: list[Chunk] = []
        calls, cost = 0, 0.0
        for budget in budgets:
            for component in budget.components:
                text = render_component_text(budget, component)
                propositions, call_cost = self._decompose(text)
                calls += 1
                cost += call_cost
                for j, proposition in enumerate(propositions or [text]):
                    chunks.append(
                        Chunk(
                            chunk_id=f"{budget.budget_id}::{component.component_id}::prop{j}",
                            text=proposition,
                            metadata={
                                **component_metadata(budget, component),
                                "proposition": j,
                            },
                            token_count=count_tokens(proposition),
                        )
                    )
        return finish(self, chunks, budgets, began, calls, cost)

    def _decompose(self, text: str) -> tuple[list[str], float]:
        try:
            call = generate_structured(
                SYSTEM_PROMPT,
                text,
                Propositions,
                purpose="propositional_chunking",
                model=settings.propositional_chunker_model or None,
            )
        except (InvalidLLMOutputError, LLMProviderError) as error:
            logger.warning("propositional_call_failed", error=str(error)[:200])
            return [], 0.0
        return call.result.propositions, call.metrics.cost_usd or 0.0
