"""Recursive: el default razonable.

Parte cada presupuesto serializado por una jerarquía de separadores naturales
(párrafo → línea → oración → palabra) y solo baja a uno más fino si el trozo
sigue siendo grande. Medido en tokens (tiktoken), comparable con el resto.
Los benchmarks recientes lo ponen entre las mejores opciones de bajo costo.

Usa RecursiveCharacterTextSplitter de langchain-text-splitters (Python puro).

Portado de chunking/strategies/recursive.py del curso.
"""

import time

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.generation.rag.chunking.base import Chunker, count_tokens
from app.generation.rag.chunking.strategies._common import budget_metadata, finish
from app.generation.rag.chunking.structural import serialize_budget
from app.generation.rag.schemas import Budget, Chunk

CHUNK_SIZE_TOKENS = 512
OVERLAP_TOKENS = 80
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]  # de grueso a fino


class RecursiveChunker(Chunker):
    strategy_name = "recursive"

    def __init__(self) -> None:
        self._splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=CHUNK_SIZE_TOKENS,
            chunk_overlap=OVERLAP_TOKENS,
            separators=SEPARATORS,
        )

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        began = time.perf_counter()
        chunks = [
            Chunk(
                chunk_id=f"{budget.budget_id}::r{i}",
                text=piece,
                metadata=budget_metadata(budget, part=i),
                token_count=count_tokens(piece),
            )
            for budget in budgets
            for i, piece in enumerate(
                self._splitter.split_text(serialize_budget(budget))
            )
        ]
        return finish(self, chunks, budgets, began)
