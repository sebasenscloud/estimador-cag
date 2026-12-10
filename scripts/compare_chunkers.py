"""Comparar estrategias de chunking sobre el corpus de presupuestos.

Carga data/budgets_sample.json y data/test_queries.json, corre las
estrategias elegidas con el comparador en memoria e imprime estadísticas del
corpus y/o el top-k de chunks que recupera cada estrategia por consulta. Con
--output escribe un reporte Markdown. Nada se persiste.

    # Gratis, sin clave: estadísticas de las 5 estrategias locales.
    uv run python -m scripts.compare_chunkers --strategies local --show-stats

    # Con OPENAI_API_KEY: todas, con consultas y reporte (~USD 0,15; propositional
    # y contextual_retrieval hacen una llamada al LLM por componente).
    uv run python -m scripts.compare_chunkers --strategies all --queries all \\
        --show-stats --show-top-k 3 --output app/generation/rag/COMPARISON_REPORT.md

    # Matryoshka: 1536 vs 768 dimensiones.
    uv run python -m scripts.compare_chunkers --models small-1536,small-768

Portado de scripts/compare_chunkers.py del curso.
"""

import argparse
import json
import time
from pathlib import Path

from app.generation.rag.analysis.comparison import ChunkingComparator
from app.generation.rag.analysis.similarity import cosine_similarity
from app.generation.rag.chunking.strategies import (
    ALL_STRATEGIES,
    API_STRATEGIES,
    LOCAL_STRATEGIES,
    build_chunkers,
)
from app.generation.rag.chunking.structural import (
    render_component_text,
    serialize_budget,
)
from app.generation.rag.embedding.embedder import MissingOpenAIKeyError, OpenAIEmbedder
from app.generation.rag.schemas import Budget

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BUDGETS_PATH = DATA_DIR / "budgets_sample.json"
QUERIES_PATH = DATA_DIR / "test_queries.json"
ALIASES = {"fixed": "fixed_size", "contextual": "contextual_retrieval"}
# Variantes de --models: (modelo, dimensiones). None = nativa (1536).
MODEL_VARIANTS = {
    "small-1536": ("text-embedding-3-small", None),
    "small-768": ("text-embedding-3-small", 768),
}


def load_budgets(limit: int | None = None) -> list[Budget]:
    raw = json.loads(BUDGETS_PATH.read_text(encoding="utf-8"))
    return [Budget.model_validate(item) for item in raw][:limit]


def load_queries(arg: str) -> list[str]:
    if not arg:
        return []
    if arg == "all":
        return json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    return [q.strip() for q in arg.split(",") if q.strip()]


def parse_strategies(arg: str) -> list[str]:
    if arg == "all":
        return list(ALL_STRATEGIES)
    if arg == "local":
        return list(LOCAL_STRATEGIES)
    names = [
        ALIASES.get(n, n)
        for n in (s.strip().replace("-", "_") for s in arg.split(","))
        if n
    ]
    unknown = sorted(set(names) - set(ALL_STRATEGIES))
    if unknown:
        raise SystemExit(
            f"Estrategia desconocida: {unknown}. Disponibles: {ALL_STRATEGIES}"
        )
    return names


def embedder_or_none(dimensions: int | None = None) -> OpenAIEmbedder | None:
    try:
        return OpenAIEmbedder(dimensions=dimensions)
    except MissingOpenAIKeyError:
        return None


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = lambda cells: "  ".join(
        c.ljust(w) for c, w in zip(cells, widths, strict=True)
    )
    return "\n".join([line(headers), line(["-" * w for w in widths]), *map(line, rows)])


def stats_table(stats: dict) -> str:
    headers = [
        "strategy",
        "chunks",
        "min",
        "p50",
        "p95",
        "max",
        "orphans",
        "obese",
        "calls",
        "cost_usd",
        "s",
    ]
    rows = [
        [
            name,
            str(s.n_chunks),
            str(s.token_distribution.min),
            str(s.token_distribution.p50),
            str(s.token_distribution.p95),
            str(s.token_distribution.max),
            str(s.n_orphan_chunks),
            str(s.n_obese_chunks),
            str(s.ingestion_api_calls),
            f"{s.ingestion_cost_usd:.6f}",
            f"{s.ingestion_seconds:.2f}",
        ]
        for name, s in stats.items()
    ]
    return format_table(headers, rows)


def print_top_k(results: dict, budgets: list[Budget], resolve_parents: bool) -> None:
    parents = {f"{b.budget_id}::parent": serialize_budget(b) for b in budgets}
    for strategy, per_query in results.items():
        print(f"\n=== {strategy} ===")
        for result in per_query:
            print(f"\nConsulta: {result.query}")
            for rank, top in enumerate(result.top_k, 1):
                print(
                    f"  {rank}. [{top.cosine:.4f}] {top.chunk_id}\n     {top.text_preview}"
                )
                parent_id = f"{top.chunk_id.split('::')[0]}::parent"
                if resolve_parents and parent_id != top.chunk_id:
                    print(
                        f"     ↑ padre {parent_id}: {parents.get(parent_id, '')[:120]}…"
                    )


def run_models(variants: list[str], budgets: list[Budget]) -> str:
    """Latencia por embedding y coseno entre dos componentes, por variante."""
    texts = [render_component_text(b, c) for b in budgets for c in b.components][:3]
    rows = []
    for variant in variants:
        _model, dims = MODEL_VARIANTS[variant]
        embedder = embedder_or_none(dims)
        if embedder is None:
            raise SystemExit("ERROR: --models necesita OPENAI_API_KEY en el .env.")
        latencies, vectors = [], []
        for text in texts:
            began = time.perf_counter()
            vectors.append(embedder.embed_one(text))
            latencies.append((time.perf_counter() - began) * 1000)
        rows.append(
            [
                variant,
                str(len(vectors[0])),
                f"{sum(latencies) / len(latencies):.1f}",
                f"{cosine_similarity(vectors[0], vectors[1]):.4f}",
            ]
        )
    return format_table(["model", "dims", "avg_latency_ms", "cosine(c0,c1)"], rows)


def write_report(path: Path, stats: dict, results: dict) -> None:
    lines = [
        "# Comparación de estrategias de chunking",
        "",
        "> Generado por `scripts/compare_chunkers.py --output`. Números reales del corpus.",
        "",
        "## Estadísticas por estrategia",
        "",
        "| strategy | chunks | min | p50 | p95 | max | huérfanos (<20) | obesos (>800) | llamadas | costo USD | s |",
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for name, s in stats.items():
        d = s.token_distribution
        lines.append(
            f"| {name} | {s.n_chunks} | {d.min} | {d.p50} | {d.p95} | {d.max} | "
            f"{s.n_orphan_chunks} | {s.n_obese_chunks} | {s.ingestion_api_calls} | "
            f"{s.ingestion_cost_usd:.6f} | {s.ingestion_seconds:.2f} |"
        )
    if results:
        lines += ["", "## Top-k por consulta y estrategia", ""]
        for query in [r.query for r in next(iter(results.values()))]:
            lines += [f"### {query}", ""]
            for name, per_query in results.items():
                result = next(r for r in per_query if r.query == query)
                tops = " · ".join(
                    f"{t.chunk_id} ({t.cosine:.3f})" for t in result.top_k
                )
                lines.append(f"- **{name}**: {tops}")
            lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReporte escrito en {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Comparar estrategias de chunking.")
    parser.add_argument(
        "--strategies",
        default="local",
        help="'all', 'local' o lista separada por comas",
    )
    parser.add_argument(
        "--queries", default="", help="'all' o lista separada por comas"
    )
    parser.add_argument("--show-stats", action="store_true")
    parser.add_argument("--show-top-k", type=int, default=0, metavar="N")
    parser.add_argument("--output", type=Path, default=None, help="Reporte Markdown")
    parser.add_argument("--limit-budgets", type=int, default=None)
    parser.add_argument("--resolve-parents", action="store_true")
    parser.add_argument("--models", default=None, help="ej. small-1536,small-768")
    args = parser.parse_args(argv)

    budgets = load_budgets(args.limit_budgets)
    if args.models:
        print(run_models([v.strip() for v in args.models.split(",")], budgets))
        return 0

    names = parse_strategies(args.strategies)
    queries = load_queries(
        args.queries or ("all" if args.show_top_k or args.output else "")
    )
    embedder = embedder_or_none()
    if embedder is None and (queries or "semantic" in names):
        raise SystemExit(
            "ERROR: las consultas y semantic necesitan OPENAI_API_KEY en el .env."
        )
    paid = [n for n in names if n in API_STRATEGIES]
    if paid:
        print(f"Aviso: {paid} llaman a una API durante el chunkeo (tienen costo).")

    comparator = ChunkingComparator(build_chunkers(names, embedder), embedder)
    stats = comparator.compute_stats(budgets)
    results = comparator.run_queries(budgets, queries, args.show_top_k or 3)

    if args.show_stats or not (args.show_top_k or args.output):
        print(stats_table(stats))
    if args.show_top_k:
        print_top_k(results, budgets, args.resolve_parents)
    if args.output:
        write_report(args.output, stats, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
