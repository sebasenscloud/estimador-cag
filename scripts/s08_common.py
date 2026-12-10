"""Piezas compartidas por los scripts del vivo de la Sesión 8 (no es un script).

- Las consultas del benchmark salen de query_examples.QUERIES: una sola fuente,
  no pueden divergir.
- Las consultas se embeben UNA vez, antes de medir: la latencia de OpenAI no
  la cambia ningún índice, así que queda fuera de las mediciones (que miden
  solo el SQL).
- Todo lo de base de datos usa la sesión async y el ChunkStore del proyecto.

Portado de scripts/s08_common.py del curso (session_08_live).
"""

import statistics
import sys
import time
from typing import Self

from app.generation.rag.embedding.embedder import MissingOpenAIKeyError, OpenAIEmbedder
from scripts.query_examples import QUERIES

EmbeddedQuery = tuple[str, str, list[float]]  # (etiqueta, consulta, vector)


def require_embedder() -> OpenAIEmbedder:
    try:
        return OpenAIEmbedder()
    except MissingOpenAIKeyError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error


def embed_benchmark_queries(embedder: OpenAIEmbedder) -> list[EmbeddedQuery]:
    print(
        f"Embebiendo las {len(QUERIES)} consultas del benchmark (fuera de las mediciones)..."
    )
    vectors = embedder.embed_texts([query for _, query in QUERIES])
    return [
        (label, query, vector)
        for (label, query), vector in zip(QUERIES, vectors, strict=True)
    ]


def vector_literal(vector: list[float]) -> str:
    """El vector como literal de pgvector: '[0.1,0.2,...]' (para pegar en psql)."""
    return "[" + ",".join(repr(component) for component in vector) + "]"


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = lambda cells: "  ".join(
        c.ljust(w) for c, w in zip(cells, widths, strict=True)
    )
    return "\n".join([line(headers), line(["-" * w for w in widths]), *map(line, rows)])


def truncate(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


class Stopwatch:
    """Context manager: milisegundos de reloj."""

    def __enter__(self) -> Self:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000


def latency_summary(samples_ms: list[float]) -> str:
    parts = [
        f"media={statistics.fmean(samples_ms):.2f} ms",
        f"mediana={statistics.median(samples_ms):.2f} ms",
    ]
    if len(samples_ms) >= 20:
        parts.append(f"p95={statistics.quantiles(samples_ms, n=20)[-1]:.2f} ms")
    return " | ".join(parts)
