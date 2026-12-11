"""Calibrar RAG_DISTANCE_THRESHOLD con consultas reales (Sesión 9, vivo).

Un umbral no se adivina: se elige mirando dónde caen las distancias de las
consultas que el corpus SÍ puede responder y de las que NO.

- Positivas: el brief de cada transcripción de ejemplo (el reformulador del
  servicio + compose_search_text), filtrado por el sector del brief, igual que
  va a hacer el pipeline. Relevante = chunk del sector correcto.
- Negativas: consultas que el corpus no puede respaldar. Fuera de dominio
  (cocina, fútbol) y software sin antecedentes en el corpus (un motor de
  videojuegos). Para estas, lo correcto es `low_confidence`.

Para cada consulta se pide el top-k real del retriever (con el umbral
desactivado) y se evalúa en Python una grilla de umbrales:

- positivas: cuántos chunks pasan (evidencia que llega a la generación);
- negativas: cuántos pasan (todo lo que pase es evidencia falsa).

El umbral bueno deja pasar evidencia en todas las positivas y nada en las
negativas. Si no existe, el corpus no separa bien y hay que decirlo.

    docker compose up -d postgres
    uv run python -m scripts.calibrate_threshold_s09

Usa el LLM (3 reformulaciones) y OpenAI para embeddings: centavos.
"""

import asyncio
import sys
from dataclasses import dataclass

from app.foundation.persistence.database import get_sessionmaker
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.query_reformulator import reformulate_query
from app.generation.rag.retriever import SemanticRetriever
from app.generation.rag.schemas import RetrievalFilters
from scripts.compare_reformulation_s09 import EXPECTED_SECTOR, TRANSCRIPTS
from scripts.s08_common import format_table

TOP_K = 10
GRID = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
NO_THRESHOLD = 2.0  # la distancia coseno nunca pasa de 2

NEGATIVES = {
    "cocina": "Traditional seafood paella recipe for six people with saffron.",
    "fútbol": "Weekend football league results and top scorers of the season.",
    "videojuego": "Physics engine for a 3D racing video game with real-time "
    "collision detection and GPU particle effects.",
}


@dataclass(frozen=True)
class Probe:
    name: str
    kind: str  # "positiva" | "negativa"
    expected_sector: str | None
    distances: list[float]
    sectors: list[str | None]


def passing(probe: Probe, threshold: float) -> int:
    return sum(distance < threshold for distance in probe.distances)


def separating_thresholds(probes: list[Probe], grid=GRID) -> list[float]:
    """Umbrales de la grilla que dan evidencia a TODAS las positivas y a ninguna negativa."""
    return [
        t
        for t in grid
        if all(passing(p, t) > 0 for p in probes if p.kind == "positiva")
        and all(passing(p, t) == 0 for p in probes if p.kind == "negativa")
    ]


async def probe(retriever, embedder, name, kind, text, filters, expected) -> Probe:
    vector = embedder.embed_one(text)
    result = await retriever.retrieve_vector(
        vector, top_k=TOP_K, distance_threshold=NO_THRESHOLD, filters=filters
    )
    return Probe(
        name=name,
        kind=kind,
        expected_sector=expected,
        distances=[chunk.distance for chunk in result.chunks],
        sectors=[chunk.sector for chunk in result.chunks],
    )


async def run() -> int:
    embedder = OpenAIEmbedder()
    retriever = SemanticRetriever(embedder=embedder, session_factory=get_sessionmaker())
    probes: list[Probe] = []

    for name, expected in EXPECTED_SECTOR.items():
        brief = reformulate_query((TRANSCRIPTS / name).read_text(encoding="utf-8"))
        print(f"{name}: sector={brief.query.sector} · {brief.search_text[:90]}…")
        filters = RetrievalFilters.from_query(brief.query)
        probes.append(
            await probe(
                retriever,
                embedder,
                name,
                "positiva",
                brief.search_text,
                filters,
                expected,
            )
        )
    for name, text in NEGATIVES.items():
        probes.append(
            await probe(
                retriever, embedder, name, "negativa", text, RetrievalFilters(), None
            )
        )

    print("\nDistancias del top-10 (sin umbral):")
    print(
        format_table(
            ["consulta", "tipo", "mejor", "5.º", "10.º"],
            [
                [
                    p.name,
                    p.kind,
                    f"{p.distances[0]:.3f}",
                    f"{p.distances[4]:.3f}",
                    f"{p.distances[-1]:.3f}",
                ]
                for p in probes
            ],
        )
    )

    print("\nChunks que pasan cada umbral (de 10):")
    print(
        format_table(
            ["umbral"] + [p.name for p in probes],
            [[f"< {t:.2f}"] + [str(passing(p, t)) for p in probes] for t in GRID],
        )
    )

    good = separating_thresholds(probes)
    if good:
        print(
            f"\nUmbrales que separan: {', '.join(f'{t:.2f}' for t in good)}. "
            "Elegí uno con margen de ambos lados."
        )
    else:
        print("\nNingún umbral de la grilla separa positivas de negativas.")
    return 0


def main() -> int:
    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
