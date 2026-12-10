"""Sentence-window: lo indexado y lo devuelto son distintos A PROPÓSITO.

Indexa oraciones sueltas (unidades chicas y precisas → buen recall) y guarda
una ventana de ±WINDOW_SIZE oraciones en `metadata.window_text`. Se embebe la
oración; al recuperar, se le da al modelo la ventana, así ve el contexto.

Diferencia con el curso: oraciones con una regex (split_sentences) en lugar de
NLTK punkt, que descarga datos en tiempo de ejecución.

Portado de chunking/strategies/sentence_window.py del curso.
"""

import time

from app.generation.rag.chunking.base import Chunker, count_tokens, split_sentences
from app.generation.rag.chunking.strategies._common import finish
from app.generation.rag.chunking.structural import component_metadata
from app.generation.rag.schemas import Budget, Chunk

WINDOW_SIZE = 2


class SentenceWindowChunker(Chunker):
    strategy_name = "sentence_window"

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        began = time.perf_counter()
        chunks: list[Chunk] = []
        for budget in budgets:
            for component in budget.components:
                sentences = split_sentences(component.description)
                for i, sentence in enumerate(sentences):
                    window = sentences[max(0, i - WINDOW_SIZE) : i + WINDOW_SIZE + 1]
                    chunks.append(
                        Chunk(
                            chunk_id=f"{budget.budget_id}::{component.component_id}::s{i}",
                            text=sentence,
                            metadata={
                                **component_metadata(budget, component),
                                "sentence_index": i,
                                "window_text": " ".join(window),
                            },
                            token_count=count_tokens(sentence),
                        )
                    )
        return finish(self, chunks, budgets, began)
