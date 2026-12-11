"""Índice HNSW de precisión completa (vector) contra el de media precisión (halfvec).

Vivo Sesión 8 · bloque 4.2. Corre las cinco consultas del benchmark dos veces,
una por índice, y muestra top-5, coincidencia y latencia lado a lado, para
confirmar que guardar en media precisión no cambia los resultados.

Cómo se elige cada índice, sin borrar nada: Postgres solo usa un índice cuya
expresión coincide con la de la consulta.
- `ORDER BY embedding <=> q`                     → chunks_embedding_idx (vector)
- `ORDER BY embedding::halfvec(1536) <=> q`      → chunks_embedding_halfvec_idx
Las dos pasan por el mismo ChunkStore.search que usa POST /search (parámetro
precision). El script verifica con EXPLAIN qué índice usa cada plan.

Requiere los dos índices (sql_s08/01_create_hnsw.sql y 03_create_halfvec.sql).

    uv run python -m scripts.compare_indexes_s08

Portado de scripts/compare_indexes_s08.py del curso.
"""

import asyncio
import statistics
import sys

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.foundation.persistence.database import get_sessionmaker
from app.generation.rag.store.repository import ChunkStore
from scripts.s08_common import (
    EmbeddedQuery,
    Stopwatch,
    embed_benchmark_queries,
    format_table,
    require_embedder,
    truncate,
    vector_literal,
)

K = 5
WARMUP_RUNS = 1
MEASURED_RUNS = 2
INDEXES = {"vector": "chunks_embedding_idx", "halfvec": "chunks_embedding_halfvec_idx"}
ORDER_BY = {
    "vector": "embedding <=> '{q}'::vector",
    "halfvec": "(embedding::halfvec(1536)) <=> '{q}'::halfvec(1536)",
}


async def index_used(session: AsyncSession, precision: str, vector: list[float]) -> str:
    order_by = ORDER_BY[precision].format(q=vector_literal(vector))
    plan = "\n".join(
        row[0]
        for row in await session.execute(
            text(f"EXPLAIN SELECT id FROM chunks ORDER BY {order_by} LIMIT {K}")
        )
    )
    return next((name for name in INDEXES.values() if name in plan), "sequential scan")


async def timed_ids(
    store: ChunkStore, session, vector, precision
) -> tuple[list[int], float]:
    samples, ids = [], []
    for run in range(WARMUP_RUNS + MEASURED_RUNS):
        with Stopwatch() as timer:
            rows = await store.search(
                session, query_vector=vector, k=K, precision=precision
            )
        if run >= WARMUP_RUNS:
            samples.append(timer.elapsed_ms)
        ids = [row.id for row in rows]
    return ids, statistics.fmean(samples)


async def compare(queries: list[EmbeddedQuery]) -> None:
    store = ChunkStore()
    async with get_sessionmaker()() as session:
        existing = {
            row[0]
            for row in await session.execute(
                text("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'")
            )
        }
        missing = set(INDEXES.values()) - existing
        if missing:
            print(
                f"ERROR: faltan índices: {sorted(missing)}. Corré los SQL 01 y 03.",
                file=sys.stderr,
            )
            raise SystemExit(1)
        for precision, expected in INDEXES.items():
            used = await index_used(session, precision, queries[0][2])
            flag = "" if used == expected else "   ⚠ no es el esperado"
            print(f"Plan con precisión {precision:<7} → {used}{flag}")

        rows, overlaps = [], []
        for _, query, vector in queries:
            vector_ids, vector_ms = await timed_ids(store, session, vector, "vector")
            half_ids, half_ms = await timed_ids(store, session, vector, "halfvec")
            overlap = len(set(vector_ids) & set(half_ids))
            overlaps.append(overlap)
            rows.append(
                [
                    truncate(query, 34),
                    ",".join(map(str, vector_ids)),
                    ",".join(map(str, half_ids)),
                    f"{overlap}/{K}",
                    f"{vector_ms:.2f}",
                    f"{half_ms:.2f}",
                ]
            )
    print()
    print(
        format_table(
            [
                "consulta",
                "top-5 vector",
                "top-5 halfvec",
                "coinciden",
                "vector_ms",
                "halfvec_ms",
            ],
            rows,
        )
    )
    print(f"\nCoincidencia total: {sum(overlaps)}/{K * len(queries)}")


def main() -> int:
    asyncio.run(compare(embed_benchmark_queries(require_embedder())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
