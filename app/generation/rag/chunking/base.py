"""Interfaz común de las estrategias de chunking.

Todas implementan Chunker, así son intercambiables en la comparación. Los
helpers compartidos mantienen idénticos el conteo de tokens y el log
`chunking_done` en todas las estrategias.

Portado de app/generation/rag/chunking/base.py del curso.
"""

import re
from abc import ABC, abstractmethod

import structlog
import tiktoken

from app.generation.rag.schemas import Budget, Chunk

logger = structlog.get_logger()

# Todas las estrategias cuentan con el tokenizer del modelo de embeddings, así
# las estadísticas son comparables. text-embedding-3-small usa cl100k_base.
_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


# Fin de oración: punto, signo de pregunta o exclamación seguido de espacio.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Oraciones con una regex (el curso usa NLTK punkt, que descarga datos en
    tiempo de ejecución). Alcanza para las descripciones del corpus."""
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def emit_chunking_done(
    *,
    strategy: str,
    chunks: list[Chunk],
    n_input_documents: int,
    extra_api_calls: int = 0,
    extra_cost_usd: float = 0.0,
    latency_ms: float = 0.0,
) -> None:
    logger.info(
        "chunking_done",
        strategy=strategy,
        n_chunks=len(chunks),
        n_input_documents=n_input_documents,
        extra_api_calls=extra_api_calls,
        extra_cost_usd=round(extra_cost_usd, 6),
        latency_ms=round(latency_ms, 1),
    )


class Chunker(ABC):
    """Una estrategia: presupuestos entran, chunks salen.

    Después de cada chunk() se actualizan last_extra_api_calls y
    last_extra_cost_usd, para que el comparador informe el costo de ingesta de
    las estrategias que llaman a una API (propositional, contextual).
    """

    last_extra_api_calls: int = 0
    last_extra_cost_usd: float = 0.0

    @property
    @abstractmethod
    def strategy_name(self) -> str: ...

    @abstractmethod
    def chunk(self, budgets: list[Budget]) -> list[Chunk]: ...
