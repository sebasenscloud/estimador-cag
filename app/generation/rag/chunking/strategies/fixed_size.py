"""Fixed-size: la línea de base degenerada.

Ventana fija de tokens con solapamiento sobre cada componente. Ignora todo
límite natural (oración, componente, estructura): las ventanas cortan a
mitad de palabra. Sirve solo como piso contra el que comparar.

Con nuestro corpus casi nunca corta: un componente ronda los 100 tokens y la
ventana es de 512. Que salga igual al estructural es un dato: el tamaño fijo
solo "funciona" cuando los documentos ya vienen chicos.

Portado de chunking/strategies/fixed_size.py del curso.
"""

import time

import tiktoken

from app.generation.rag.chunking.base import Chunker
from app.generation.rag.chunking.strategies._common import finish
from app.generation.rag.chunking.structural import (
    component_metadata,
    render_component_text,
)
from app.generation.rag.schemas import Budget, Chunk

CHUNK_SIZE_TOKENS = 512
OVERLAP_TOKENS = 80
_ENCODING = tiktoken.get_encoding("cl100k_base")


class FixedSizeChunker(Chunker):
    strategy_name = "fixed_size"

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        began = time.perf_counter()
        step = CHUNK_SIZE_TOKENS - OVERLAP_TOKENS
        chunks: list[Chunk] = []
        for budget in budgets:
            for component in budget.components:
                tokens = _ENCODING.encode(render_component_text(budget, component))
                for part, start in enumerate(
                    range(0, max(len(tokens) - OVERLAP_TOKENS, 1), step)
                ):
                    window = tokens[start : start + CHUNK_SIZE_TOKENS]
                    chunks.append(
                        Chunk(
                            chunk_id=f"{budget.budget_id}::{component.component_id}::p{part}",
                            text=_ENCODING.decode(window),
                            metadata={
                                **component_metadata(budget, component),
                                "part": part,
                            },
                            token_count=len(window),
                        )
                    )
        return finish(self, chunks, budgets, began)
