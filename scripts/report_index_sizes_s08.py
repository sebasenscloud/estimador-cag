"""Estado de los índices de la tabla chunks: tipo, tamaño y uso.

Vivo Sesión 8: correrlo antes y después de cada decisión de índices (crear,
borrar, reindexar). Fuentes: pg_stat_user_indexes (uso), pg_relation_size
(tamaño) y pg_am (método: btree / gin / hnsw). Solo lee: se puede correr en
cualquier momento.

    uv run python -m scripts.report_index_sizes_s08

Portado de scripts/report_index_sizes_s08.py del curso.
"""

import asyncio

from sqlalchemy import text

from app.foundation.persistence.database import get_sessionmaker
from scripts.s08_common import format_table

REPORT_SQL = text(
    """
    SELECT i.indexrelname AS index_name,
           am.amname AS index_type,
           pg_size_pretty(pg_relation_size(i.indexrelid)) AS size,
           i.idx_scan AS scans,
           COALESCE(i.last_idx_scan::text, 'never') AS last_used
    FROM pg_stat_user_indexes i
    JOIN pg_class c ON c.oid = i.indexrelid
    JOIN pg_am am ON am.oid = c.relam
    WHERE i.relname = 'chunks'
    ORDER BY pg_relation_size(i.indexrelid) DESC
    """
)
TABLE_SQL = text(
    "SELECT pg_size_pretty(pg_table_size('chunks')) AS table_size, "
    "(SELECT count(*) FROM chunks) AS chunk_count"
)


async def report() -> None:
    async with get_sessionmaker()() as session:
        table = (await session.execute(TABLE_SQL)).one()
        rows = (await session.execute(REPORT_SQL)).all()
    print(f"Tabla chunks: {table.chunk_count} filas, {table.table_size}\n")
    print(
        format_table(
            ["índice", "tipo", "tamaño", "scans", "último uso"],
            [
                [r.index_name, r.index_type, r.size, str(r.scans), r.last_used[:19]]
                for r in rows
            ],
        )
    )
    print(
        "\nUn índice vectorial con scans = 0 después de búsquedas semánticas casi siempre "
        "significa que el operador de la consulta no coincide con su operator class."
    )


def main() -> int:
    asyncio.run(report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
