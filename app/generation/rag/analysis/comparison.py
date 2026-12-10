"""Comparación de estrategias de chunking: dos señales informales.

1. Estadísticas del corpus por estrategia: cuántos chunks, la distribución de
   tokens y cuántos degenerados (huérfanos < 20 tokens, obesos > 800). A
   simple vista se ve qué estrategia descompone bien y cuál se desarma.
2. Top-k por coseno sobre un set fijo de consultas: los mejores chunks de cada
   estrategia con su similitud, para leer en pantalla y juzgar a ojo
   (relevancia binaria). Las métricas formales (recall@k, NDCG) son de la
   Sesión 11.

Nada se persiste: todo vive en memoria (la persistencia es de la Sesión 8).
Cada estrategia se chunkea UNA vez por lista de presupuestos (memoizado), así
pedir estadísticas y consultas no duplica las llamadas caras al LLM.

Diferencia con el curso: el embedder es opcional. Sin él (sin
OPENAI_API_KEY) igual se pueden sacar las estadísticas de las estrategias
locales; solo las consultas y semantic lo necesitan.

Portado de app/generation/rag/analysis/comparison.py del curso.
"""

import time

from pydantic import BaseModel, Field

from app.generation.rag.analysis.similarity import cosine_similarity, percentile
from app.generation.rag.chunking.base import Chunker
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.schemas import Budget, Chunk

ORPHAN_MAX_TOKENS = 20
OBESE_MIN_TOKENS = 800


class TokenDistribution(BaseModel):
    min: int = 0
    p50: float = 0.0
    p95: float = 0.0
    max: int = 0


class ChunkingStats(BaseModel):
    strategy: str
    n_chunks: int
    token_distribution: TokenDistribution
    n_orphan_chunks: int
    n_obese_chunks: int
    ingestion_api_calls: int
    ingestion_cost_usd: float
    ingestion_seconds: float


class TopChunk(BaseModel):
    chunk_id: str
    cosine: float
    text_preview: str


class QueryResult(BaseModel):
    strategy: str
    query: str
    top_k: list[TopChunk] = Field(default_factory=list)


class CompareRequest(BaseModel):
    budgets: list[Budget] = Field(min_length=1)
    queries: list[str] = Field(default_factory=list)
    strategies: list[str] = Field(default_factory=list)  # vacía = todas
    top_k: int = Field(default=3, ge=1, le=10)


class CompareResponse(BaseModel):
    stats_per_strategy: dict[str, ChunkingStats]
    queries_per_strategy: dict[str, list[QueryResult]]


def preview(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


class ChunkingComparator:
    def __init__(
        self, chunkers: list[Chunker], embedder: OpenAIEmbedder | None
    ) -> None:
        self._chunkers = chunkers
        self._embedder = embedder
        self._materialized: dict[str, dict] | None = None
        self._materialized_for: list[Budget] | None = None

    def _materialize(self, budgets: list[Budget]) -> dict[str, dict]:
        """Chunkea cada estrategia una sola vez por lista de presupuestos."""
        if self._materialized is not None and self._materialized_for is budgets:
            return self._materialized
        out = {}
        for chunker in self._chunkers:
            began = time.perf_counter()
            chunks = chunker.chunk(budgets)
            out[chunker.strategy_name] = {
                "chunks": chunks,
                "seconds": time.perf_counter() - began,
                "calls": chunker.last_extra_api_calls,
                "cost": chunker.last_extra_cost_usd,
            }
        self._materialized, self._materialized_for = out, budgets
        return out

    def compute_stats(self, budgets: list[Budget]) -> dict[str, ChunkingStats]:
        return {
            name: stats_for(
                name, data["chunks"], data["seconds"], data["calls"], data["cost"]
            )
            for name, data in self._materialize(budgets).items()
        }

    def run_queries(
        self, budgets: list[Budget], queries: list[str], top_k: int = 3
    ) -> dict[str, list[QueryResult]]:
        if not queries:
            return {}
        if self._embedder is None:
            raise RuntimeError(
                "Las consultas top-k necesitan OPENAI_API_KEY (embeddings)."
            )
        query_vectors = dict(
            zip(queries, self._embedder.embed_texts(queries), strict=True)
        )
        results = {}
        for name, data in self._materialize(budgets).items():
            embedded = self._embedder.embed_many(data["chunks"])
            results[name] = [
                QueryResult(
                    strategy=name,
                    query=query,
                    top_k=sorted(
                        (
                            TopChunk(
                                chunk_id=chunk.chunk_id,
                                cosine=round(
                                    cosine_similarity(
                                        query_vectors[query], chunk.embedding
                                    ),
                                    4,
                                ),
                                text_preview=preview(chunk.text),
                            )
                            for chunk in embedded
                        ),
                        key=lambda top: top.cosine,
                        reverse=True,
                    )[:top_k],
                )
                for query in queries
            ]
        return results


def stats_for(
    name: str, chunks: list[Chunk], seconds: float, calls: int, cost: float
) -> ChunkingStats:
    tokens = [chunk.token_count for chunk in chunks]
    return ChunkingStats(
        strategy=name,
        n_chunks=len(chunks),
        token_distribution=TokenDistribution(
            min=min(tokens, default=0),
            p50=round(percentile(tokens, 50), 1),
            p95=round(percentile(tokens, 95), 1),
            max=max(tokens, default=0),
        ),
        n_orphan_chunks=sum(1 for t in tokens if t < ORPHAN_MAX_TOKENS),
        n_obese_chunks=sum(1 for t in tokens if t > OBESE_MIN_TOKENS),
        ingestion_api_calls=calls,
        ingestion_cost_usd=round(cost, 6),
        ingestion_seconds=round(seconds, 3),
    )
