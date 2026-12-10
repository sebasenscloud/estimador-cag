"""Semantic: cortar donde cambia el tema.

Embebe las oraciones consecutivas de cada presupuesto y corta donde la
distancia (1 - coseno) entre una oración y la siguiente supera el percentil
BREAKPOINT_PERCENTILE de todas las distancias del documento: solo los saltos
de tema más bruscos se vuelven límites.

El precio: hay que embeber DURANTE LA INGESTA (una pasada extra de embeddings
sobre todo el corpus) antes de responder una sola consulta. Ese costo se
reporta explícito (barato con text-embedding-3-small, pero no gratis).

Diferencia con el curso: el curso envuelve SemanticChunker de
langchain-experimental + langchain-openai. Acá es el mismo algoritmo
(percentil de distancias entre oraciones) en ~30 líneas con nuestro embedder
y nuestra similitud coseno: sin dos dependencias más y se ve qué hace.
"""

import time

from app.generation.rag.analysis.similarity import cosine_similarity, percentile
from app.generation.rag.chunking.base import Chunker, count_tokens, split_sentences
from app.generation.rag.chunking.strategies._common import budget_metadata, finish
from app.generation.rag.chunking.structural import serialize_budget
from app.generation.rag.embedding.embedder import OpenAIEmbedder, estimated_cost_usd
from app.generation.rag.schemas import Budget, Chunk

BREAKPOINT_PERCENTILE = 95


def semantic_groups(sentences: list[str], vectors: list[list[float]]) -> list[str]:
    """Agrupa oraciones consecutivas; corta donde la distancia es un pico."""
    if len(sentences) < 2:
        return [" ".join(sentences)] if sentences else []
    distances = [
        1 - cosine_similarity(vectors[i], vectors[i + 1])
        for i in range(len(vectors) - 1)
    ]
    threshold = percentile(distances, BREAKPOINT_PERCENTILE)
    groups, current = [], [sentences[0]]
    for sentence, distance in zip(sentences[1:], distances, strict=True):
        if distance > threshold:
            groups.append(" ".join(current))
            current = []
        current.append(sentence)
    groups.append(" ".join(current))
    return groups


class SemanticChunker(Chunker):
    strategy_name = "semantic"

    def __init__(self, embedder: OpenAIEmbedder) -> None:
        self._embedder = embedder

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        began = time.perf_counter()
        chunks: list[Chunk] = []
        calls = tokens = 0
        for budget in budgets:
            # Por líneas y oraciones: el encabezado y cada campo quedan separados.
            sentences = [
                s
                for line in serialize_budget(budget).splitlines()
                for s in split_sentences(line)
            ]
            vectors = self._embedder.embed_texts(sentences)  # un lote por presupuesto
            calls += 1
            tokens += sum(count_tokens(s) for s in sentences)
            for i, piece in enumerate(semantic_groups(sentences, vectors)):
                chunks.append(
                    Chunk(
                        chunk_id=f"{budget.budget_id}::sem{i}",
                        text=piece,
                        metadata=budget_metadata(budget, part=i),
                        token_count=count_tokens(piece),
                    )
                )
        return finish(self, chunks, budgets, began, calls, estimated_cost_usd(tokens))
