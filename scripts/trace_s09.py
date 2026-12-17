"""Trace manual de una transcripción por el sistema actual (Sesión 9, ejercicio previo).

Script de CLIENTE: hace las llamadas que pide el ejercicio y muestra la salida cruda.
No agrega comportamiento al servicio (ni reformulación, ni filtros, ni generación).

    docker compose up -d postgres
    uv run python -m scripts.trace_s09 examples/transcripts/02_ambiguous.txt

Pasos:

1. Embeber la transcripción completa con el MISMO embedder que usa la ingesta
   (`text-embedding-3-small`, 1536 dimensiones) y mostrar dimensión, norma L2 y
   la primera y la última componente. No hay endpoint que devuelva el vector
   crudo (se embebe adentro de /search), así que se llama al embedder directo.
2. `POST /api/v1/search` con la transcripción y k=5, por HTTP contra la app real
   (TestClient: la misma app, sin levantar un servidor). Se muestra el status y
   el cuerpo tal cual, aunque sea un error.
3. Si el endpoint rechaza la transcripción (hoy: 422, porque `SearchRequest`
   acepta hasta 2000 caracteres), se corre el MISMO `SemanticRetriever` que usa
   el endpoint, sin la validación HTTP, para ver qué chunks devolvería.

Usa OpenAI (fracciones de centavo). Basado en examples/trace_s09.py del curso.
"""

import asyncio
import json
import math
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app.foundation.persistence.database import get_sessionmaker
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.retriever import SemanticRetriever
from app.main import app

DEFAULT_TRANSCRIPT = Path("examples/transcripts/02_ambiguous.txt")
TOP_K = 5
PREVIEW_CHARS = 110


def vector_stats(vector: list[float]) -> dict:
    return {
        "dimensionality": len(vector),
        "l2_norm": math.sqrt(sum(component * component for component in vector)),
        "first_component": vector[0],
        "last_component": vector[-1],
    }


def print_header(title: str) -> None:
    print("=" * 78)
    print(title)
    print("=" * 78)


def print_hits(results: list[dict]) -> None:
    print(
        f"  {'#':>2}  {'chunk':>5}  {'distance':>8}  {'sector':<14}  {'budget_id':<12}  contenido"
    )
    for rank, hit in enumerate(results, start=1):
        meta = hit.get("metadata") or {}
        preview = " ".join(hit["content"].split())[:PREVIEW_CHARS]
        print(
            f"  {rank:>2}  {hit['chunk_id']:>5}  {hit['distance']:>8.4f}  "
            f"{meta.get('client_sector', '?')!s:<14}  {meta.get('budget_id', '?')!s:<12}  "
            f"{preview}"
        )
    distances = [hit["distance"] for hit in results]
    if distances:
        print(
            f"\n  banda de distancias: {min(distances):.4f} – {max(distances):.4f} "
            f"(diferencia {max(distances) - min(distances):.4f})"
        )


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else DEFAULT_TRANSCRIPT
    text = path.read_text(encoding="utf-8")
    embedder = OpenAIEmbedder()

    print_header("PASO 1 · embedding de la transcripción completa")
    stats = vector_stats(embedder.embed_one(text))
    print(f"transcripción   : {path} ({len(text)} caracteres)")
    print(f"modelo          : {embedder.model}")
    for name, value in stats.items():
        print(
            f"{name:<16}: {value:.6f}"
            if isinstance(value, float)
            else f"{name:<16}: {value}"
        )
    print()

    print_header(
        f"PASO 2 · POST /api/v1/search (k={TOP_K}, query = transcripción completa)"
    )
    payload = {"query": text, "k": TOP_K}
    with TestClient(app) as client:
        response = client.post("/api/v1/search", json=payload)
    print(f"status          : {response.status_code}")
    body = response.json()
    if response.status_code == 200:
        print_hits(body["results"])
        print("\n--- JSON crudo ---")
        print(json.dumps(body, ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(body, ensure_ascii=False, indent=2)[:1200])
    print()

    print_header(
        "PASO 3 · el mismo SemanticRetriever del endpoint, sin la validación HTTP"
    )
    retriever = SemanticRetriever(embedder=embedder, session_factory=get_sessionmaker())
    result = asyncio.run(retriever.search(query=text, k=TOP_K)).model_dump()
    print(f"search_time_ms  : {result['search_time_ms']}")
    print_hits(result["results"])
    print("\n--- JSON crudo ---")
    result["query"] = result["query"][:80] + "…"
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
