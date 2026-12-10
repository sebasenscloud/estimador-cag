"""Latencia SQL de la búsqueda sobre las cinco consultas del benchmark.

Vivo Sesión 8 · bloque 2.1 (línea de base sin índice) y 2.2 (repetir apenas se
crea el HNSW, para ver el antes y el después).

Diferencia con query_examples.py: aquel pasa por HTTP y su tiempo incluye el
viaje a OpenAI, que ningún índice cambia. Este embebe cada consulta UNA vez y
mide solo el SQL (lo que el índice sí cambia): 1 corrida de calentamiento
(descartada) + MEASURED_RUNS medidas por consulta. Usa el mismo SELECT que
POST /search (ChunkStore.search).

Al final imprime el literal pgvector de la primera consulta, para pegarlo en
psql en el demo del antipatrón (sql_s08/02_test_antipatron.sql).

    uv run python -m scripts.measure_baseline_s08

Portado de scripts/measure_baseline_s08.py del curso.
"""

import argparse
import asyncio
import statistics

from sqlalchemy import func, select

from app.foundation.persistence.database import get_sessionmaker
from app.generation.rag.store.models import ChunkRow
from app.generation.rag.store.repository import ChunkStore
from scripts.s08_common import (
    EmbeddedQuery,
    Stopwatch,
    embed_benchmark_queries,
    format_table,
    latency_summary,
    require_embedder,
    truncate,
    vector_literal,
)

K = 5
WARMUP_RUNS = 1


async def measure(queries: list[EmbeddedQuery], runs: int) -> None:
    store = ChunkStore()
    rows, all_samples = [], []
    async with get_sessionmaker()() as session:
        total = (
            await session.execute(select(func.count()).select_from(ChunkRow))
        ).scalar_one()
        print(f"Chunks en la tabla: {total}")
        for _, query, vector in queries:
            samples, count = [], 0
            for run in range(WARMUP_RUNS + runs):
                with Stopwatch() as timer:
                    results = await store.search(session, query_vector=vector, k=K)
                if run >= WARMUP_RUNS:
                    samples.append(timer.elapsed_ms)
                count = len(results)
            all_samples.extend(samples)
            deviation = statistics.stdev(samples) if len(samples) > 1 else 0.0
            rows.append(
                [
                    truncate(query, 42),
                    f"{statistics.fmean(samples):.2f}",
                    f"{deviation:.2f}",
                    str(count),
                ]
            )
    print()
    print(format_table(["consulta", "media_ms", "desvío_ms", "resultados"], rows))
    print(
        f"\nResumen ({len(all_samples)} corridas medidas): {latency_summary(all_samples)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Latencia SQL de la búsqueda.")
    parser.add_argument(
        "--runs", type=int, default=2, help="Corridas medidas por consulta"
    )
    parser.add_argument(
        "--no-literal", action="store_true", help="No imprimir el vector"
    )
    args = parser.parse_args(argv)

    queries = embed_benchmark_queries(require_embedder())
    asyncio.run(measure(queries, args.runs))
    if not args.no_literal:
        _, query, vector = queries[0]
        print(f'\nLiteral pgvector de la consulta 1 ("{truncate(query, 60)}"):')
        print(vector_literal(vector))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
