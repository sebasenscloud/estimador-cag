"""Contextual Retrieval (técnica de Anthropic).

A cada chunk estructural se le antepone un párrafo corto, generado por un
LLM, que lo sitúa dentro de su presupuesto padre. Anthropic reporta hasta
-67% de fallas de recuperación combinándolo con BM25 contextual y reranking.

El documento padre va en el system con `cache_control`: la idea es pagar el
prefijo (grande) una vez por presupuesto y leerlo del caché para el resto de
sus chunks. Ojo: el caché de prompts tiene un mínimo de tokens por bloque
(del orden de 1.024 o más según el modelo) y nuestros presupuestos serializados
rondan los 300-500 tokens, así que con este corpus el caché NO se activa (los
logs lo muestran: cache_read_tokens en 0). Con documentos reales, sí.

Es la estrategia más cara y la más pedagógica: una llamada por componente.

Diferencia con el curso: el curso usa el SDK de Anthropic con
claude-sonnet-4-5; acá va por nuestro wrapper (generate_text sobre LiteLLM),
con CONTEXTUAL_CHUNKER_MODEL (vacío = LLM_MODEL, Haiku).

Portado de chunking/strategies/contextual_retrieval.py del curso.
"""

import time

import structlog

from app.config import settings
from app.foundation.llm.wrapper import LLMProviderError, generate_text
from app.generation.rag.chunking.base import Chunker, count_tokens
from app.generation.rag.chunking.strategies._common import finish
from app.generation.rag.chunking.structural import (
    component_metadata,
    render_component_text,
    serialize_budget,
)
from app.generation.rag.schemas import Budget, Chunk

logger = structlog.get_logger()

MAX_CONTEXT_TOKENS = 200

# Prompt canónico de Contextual Retrieval de Anthropic.
CHUNK_CONTEXT_PROMPT = (
    "Here is the chunk we want to situate within the whole document:\n"
    "<chunk>\n{chunk}\n</chunk>\n\n"
    "Please give a short succinct context to situate this chunk within the "
    "overall document for the purposes of improving search retrieval of the "
    "chunk. Answer only with the succinct context and nothing else."
)


class ContextualRetrievalChunker(Chunker):
    strategy_name = "contextual_retrieval"

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        began = time.perf_counter()
        chunks: list[Chunk] = []
        calls, cost = 0, 0.0
        for budget in budgets:
            parent_doc = serialize_budget(budget)
            for component in budget.components:
                base_text = render_component_text(budget, component)
                context, call_cost = self._situate(parent_doc, base_text)
                calls += 1
                cost += call_cost
                text = f"{context}\n\n{base_text}" if context else base_text
                chunks.append(
                    Chunk(
                        chunk_id=f"{budget.budget_id}::{component.component_id}",
                        text=text,
                        metadata={
                            **component_metadata(budget, component),
                            "generated_context": context,
                        },
                        token_count=count_tokens(text),
                    )
                )
        return finish(self, chunks, budgets, began, calls, cost)

    def _situate(self, parent_doc: str, chunk_text: str) -> tuple[str, float]:
        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": f"<document>\n{parent_doc}\n</document>",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {"role": "user", "content": CHUNK_CONTEXT_PROMPT.format(chunk=chunk_text)},
        ]
        try:
            call = generate_text(
                messages,
                purpose="contextual_chunking",
                model=settings.contextual_chunker_model or None,
                max_tokens=MAX_CONTEXT_TOKENS,
            )
        except LLMProviderError as error:
            logger.warning("contextual_call_failed", error=str(error)[:200])
            return "", 0.0
        logger.info("contextual_chunk_context", context=call.result)
        return call.result, call.metrics.cost_usd or 0.0
