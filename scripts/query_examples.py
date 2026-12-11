"""Prueba de la búsqueda semántica sobre el corpus persistido (Sesión 8, paso 6).

Reemplaza al compare.py de la Sesión 7 (similitud entre dos textos sueltos):
acá se ejercita el camino real de recuperación por HTTP, con cinco consultas
que miran el corpus desde ángulos distintos.

Idempotente: primero ingiere data/budgets_sample.json (un documento por
presupuesto); los que ya están responden 409 y se saltean, así correrlo de
nuevo no duplica datos. Usa OpenAI (fracciones de centavo).

    docker compose up -d postgres && uv run alembic upgrade head
    uv run uvicorn app.main:app --port 8000          # en otra terminal
    uv run python -m scripts.query_examples | tee output_examples.txt

Basado en scripts/query_examples.py del curso (session_08_live).
"""

import json
import sys
from pathlib import Path

import httpx

from app.config import settings

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "budgets_sample.json"
TOP_K = 5
PREVIEW_CHARS = 120

# Los cinco ángulos del enunciado.
QUERIES: list[tuple[str, str]] = [
    (
        "Componente directo conocido (sanity check)",
        "REST API development with JWT authentication for financial sector",
    ),
    (
        "Reformulación semántica (mismo concepto, otro vocabulario)",
        "secure backend service with token-based access control for banking applications",
    ),
    (
        "Dominio distinto (no debería estar en el corpus)",
        "mobile application for restaurant reservations",
    ),
    ("Consulta ambigua (sin match dominante)", "integration with external system"),
    (
        "Consulta muy específica (vocabulario técnico preciso)",
        "migration from monolith to microservices architecture using Kubernetes",
    ),
]


def ingest_corpus(client: httpx.Client) -> tuple[int, int]:
    """Un documento por presupuesto; 409 = ya ingerido (se saltea)."""
    created = skipped = 0
    for budget in json.loads(CORPUS_PATH.read_text(encoding="utf-8")):
        response = client.post(
            "/api/v1/embeddings/ingest",
            json={
                "source_path": f"data/budgets_sample.json#{budget['budget_id']}",
                "document_type": "historical_budget",
                "content": budget,
            },
        )
        if response.status_code == 409:
            skipped += 1
            continue
        response.raise_for_status()
        created += 1
    return created, skipped


def preview(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= PREVIEW_CHARS else flat[: PREVIEW_CHARS - 1] + "…"


def component_name(content: str) -> str:
    """El nombre del componente: los primeros 120 caracteres del content son el
    encabezado de contexto (proyecto, sector), igual en todo un presupuesto."""
    for line in content.splitlines():
        if line.startswith("Component: "):
            return line.removeprefix("Component: ")
    return ""


def format_results(label: str, query: str, data: dict) -> str:
    lines = [
        "=" * 100,
        f"{label}",
        f'Consulta: "{query}"   (k={data["k"]}, {data["search_time_ms"]} ms)',
        "-" * 100,
    ]
    for rank, hit in enumerate(data["results"], 1):
        trace = hit["metadata"].get("chunk_id", "")
        lines.append(
            f"{rank}. chunk_id={hit['chunk_id']:<4} distance={hit['distance']:.4f}  "
            f"{hit['chunk_type']}  {trace}  → {component_name(hit['content'])}"
        )
        lines.append(f"   {preview(hit['content'])}")
    if not data["results"]:
        lines.append("(sin resultados: el corpus está vacío)")
    return "\n".join(lines)


def main(base_url: str | None = None) -> int:
    base_url = base_url or settings.estimator_api_url
    with httpx.Client(base_url=base_url, timeout=120.0) as client:
        try:
            client.get("/").raise_for_status()
        except httpx.HTTPError:
            print(
                f"ERROR: el servicio no responde en {base_url}. ¿Está corriendo?",
                file=sys.stderr,
            )
            return 1
        created, skipped = ingest_corpus(client)
        print(f"Corpus: {created} documentos ingeridos, {skipped} ya estaban (409).\n")
        for label, query in QUERIES:
            response = client.post("/api/v1/search", json={"query": query, "k": TOP_K})
            response.raise_for_status()
            print(format_results(label, query, response.json()))
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
