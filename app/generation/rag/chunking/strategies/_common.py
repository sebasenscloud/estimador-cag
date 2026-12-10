"""Piezas compartidas por las estrategias: metadata de presupuesto y el
cierre estándar de cada corrida (contadores de costo + log chunking_done)."""

import time

from app.generation.rag.chunking.base import Chunker, emit_chunking_done
from app.generation.rag.schemas import Budget, Chunk


def budget_metadata(budget: Budget, **extra) -> dict:
    """Metadata de un chunk que cubre el presupuesto entero (no un componente)."""
    return {
        "budget_id": budget.budget_id,
        "client_sector": budget.client_metadata.sector,
        "main_technology": budget.main_technology,
        "year": budget.year,
        **extra,
    }


def finish(
    chunker: Chunker,
    chunks: list[Chunk],
    budgets: list[Budget],
    began: float,
    api_calls: int = 0,
    cost_usd: float = 0.0,
) -> list[Chunk]:
    chunker.last_extra_api_calls = api_calls
    chunker.last_extra_cost_usd = cost_usd
    emit_chunking_done(
        strategy=chunker.strategy_name,
        chunks=chunks,
        n_input_documents=len(budgets),
        extra_api_calls=api_calls,
        extra_cost_usd=cost_usd,
        latency_ms=(time.perf_counter() - began) * 1000,
    )
    return chunks
