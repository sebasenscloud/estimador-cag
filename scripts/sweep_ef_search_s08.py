"""Barrido de `hnsw.ef_search`: latencia frente a recall.

Vivo Sesión 8 · bloque 3.1. HNSW es APROXIMADO: no garantiza devolver los k
vecinos exactos. `ef_search` es cuántos candidatos explora el grafo en cada
búsqueda (default de pgvector: 40). Más candidatos → más recall, más latencia.
Este script dibuja las dos curvas (el recall se satura, la latencia sigue
creciendo) para elegir un valor con números.

1. Verdad de fondo: cada consulta con `SET LOCAL enable_indexscan = off`
   (sequential scan forzado: exacto por definición, recall = 1).
2. Para cada ef_search en EF_SEARCH_VALUES: `SET LOCAL hnsw.ef_search = N`
   en una transacción, las cinco consultas (1 calentamiento + 2 medidas),
   latencia y top-k.
3. Recall por consulta = |top-k del índice ∩ top-k exacto| / k.
4. ★ marca el ef_search más chico con recall a menos de 0,005 del mejor
   observado (o ≥ 0,99): de ahí para arriba, rendimientos decrecientes.

Habla con la base directamente (no por /search): `SET LOCAL` solo afecta a la
transacción que lo emite, así que la medición tiene que ser dueña de la sesión.

    uv run python -m scripts.sweep_ef_search_s08
    uv run python -m scripts.sweep_ef_search_s08 --k 10

Portado de scripts/sweep_ef_search_s08.py del curso.
"""

import argparse
import asyncio
import statistics

from sqlalchemy import text

from app.foundation.persistence.database import get_sessionmaker
from app.generation.rag.store.repository import ChunkStore
from scripts.s08_common import (
    EmbeddedQuery,
    Stopwatch,
    embed_benchmark_queries,
    format_table,
    require_embedder,
)

EF_SEARCH_VALUES = [10, 20, 40, 80, 120, 200]
PGVECTOR_DEFAULT_EF = 40
WARMUP_RUNS = 1
MEASURED_RUNS = 2
RECALL_TOLERANCE = 0.005


async def ground_truth(
    store: ChunkStore, queries: list[EmbeddedQuery], k: int
) -> tuple[dict[str, list[int]], float]:
    """Top-k exacto por consulta con sequential scan forzado."""
    truth, latencies = {}, []
    async with get_sessionmaker()() as session, session.begin():
        await session.execute(text("SET LOCAL enable_indexscan = off"))
        for _, query, vector in queries:
            with Stopwatch() as timer:
                rows = await store.search(session, query_vector=vector, k=k)
            latencies.append(timer.elapsed_ms)
            truth[query] = [row.id for row in rows]
    return truth, statistics.fmean(latencies)


async def sweep_one(
    store: ChunkStore,
    queries: list[EmbeddedQuery],
    truth: dict[str, list[int]],
    ef_search: int,
    k: int,
) -> tuple[float, float]:
    """(latencia media en ms, recall medio) para un valor de ef_search."""
    latencies, recalls = [], []
    async with get_sessionmaker()() as session, session.begin():
        # SET no acepta parámetros; ef_search es un int nuestro, no del usuario.
        await session.execute(text(f"SET LOCAL hnsw.ef_search = {int(ef_search)}"))
        for _, query, vector in queries:
            samples, top_ids = [], []
            for run in range(WARMUP_RUNS + MEASURED_RUNS):
                with Stopwatch() as timer:
                    rows = await store.search(session, query_vector=vector, k=k)
                if run >= WARMUP_RUNS:
                    samples.append(timer.elapsed_ms)
                top_ids = [row.id for row in rows]
            latencies.append(statistics.fmean(samples))
            recalls.append(len(set(truth[query]) & set(top_ids)) / k)
    return statistics.fmean(latencies), statistics.fmean(recalls)


def recommendation_labels(results: list[tuple[int, float, float]]) -> dict[int, str]:
    """★ en el punto justo entre recall y latencia."""
    best = max(recall for _, _, recall in results)
    threshold = min(0.99, best - RECALL_TOLERANCE)
    recommended = next(
        (ef for ef, _, recall in results if recall >= threshold), results[-1][0]
    )
    labels = {}
    for ef, _, recall in results:
        if ef == recommended:
            label = "★ recomendado"
        elif ef < recommended:
            label = "rápido / baja calidad" if recall < 0.95 else "bueno"
        else:
            label = "rendimientos decrecientes"
        if ef == PGVECTOR_DEFAULT_EF:
            label += " (default de pgvector)"
        labels[ef] = label
    return labels


async def run_sweep(k: int) -> None:
    queries = embed_benchmark_queries(require_embedder())
    store = ChunkStore()
    print("Paso 1/2: verdad de fondo con sequential scan forzado (recall = 1)...")
    truth, seq_latency = await ground_truth(store, queries, k)
    print(
        f"  sequential scan: {seq_latency:.1f} ms de media (la referencia sin índice)"
    )
    print(f"Paso 2/2: barriendo hnsw.ef_search en {EF_SEARCH_VALUES} (k={k})...")
    results = []
    for ef in EF_SEARCH_VALUES:
        latency, recall = await sweep_one(store, queries, truth, ef, k)
        results.append((ef, latency, recall))
        print(f"  ef_search={ef:<4} latencia={latency:7.2f} ms  recall={recall:.3f}")
    labels = recommendation_labels(results)
    print()
    print(
        format_table(
            ["ef_search", "latencia_ms", "recall", "recomendación"],
            [
                [str(ef), f"{lat:.2f}", f"{rec:.3f}", labels[ef]]
                for ef, lat, rec in results
            ],
        )
    )
    print(
        "\nCómo leerlo: el recall se satura y la latencia sigue creciendo; elegí el "
        "ef_search más chico pasado el codo del recall."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Barrido de hnsw.ef_search.")
    parser.add_argument(
        "--k", type=int, default=5, help="Vecinos por consulta (recall@k)"
    )
    args = parser.parse_args(argv)
    asyncio.run(run_sweep(args.k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
