"""Hierarchical (padre-hijo): dos niveles a la vez.

Hijos = componentes (chicos y específicos → buen recall). Padre = el
presupuesto entero (grande, contexto completo → bueno para el generador).
Cada hijo lleva `metadata.parent_chunk_id`; el retriever de la Sesión 8
decidirá qué nivel devolver.

Portado de chunking/strategies/hierarchical.py del curso.
"""

import time

from app.generation.rag.chunking.base import Chunker, count_tokens
from app.generation.rag.chunking.strategies._common import budget_metadata, finish
from app.generation.rag.chunking.structural import (
    component_metadata,
    render_component_text,
    serialize_budget,
)
from app.generation.rag.schemas import Budget, Chunk


class HierarchicalChunker(Chunker):
    strategy_name = "hierarchical"

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        began = time.perf_counter()
        chunks: list[Chunk] = []
        for budget in budgets:
            parent_id = f"{budget.budget_id}::parent"
            parent_text = serialize_budget(budget)
            chunks.append(
                Chunk(
                    chunk_id=parent_id,
                    text=parent_text,
                    metadata=budget_metadata(budget, level="parent"),
                    token_count=count_tokens(parent_text),
                )
            )
            for component in budget.components:
                child_text = render_component_text(budget, component)
                chunks.append(
                    Chunk(
                        chunk_id=f"{budget.budget_id}::{component.component_id}",
                        text=child_text,
                        metadata={
                            **component_metadata(budget, component),
                            "level": "child",
                            "parent_chunk_id": parent_id,
                        },
                        token_count=count_tokens(child_text),
                    )
                )
        return finish(self, chunks, budgets, began)
