"""Inserta chunks sintéticos con embeddings REALES para simular el crecimiento.

Vivo Sesión 8, dos usos:

- Pre-flight (ej. 30000): engordar el corpus para que la línea de base sin
  índice se mida en cientos de milisegundos y se note el antes y el después
  del HNSW. Con los 60 chunks reales, un sequential scan tarda menos de 1 ms.
- Bloque 5.2 (por defecto 100): crecimiento después del lanzamiento, antes del
  ciclo de mantenimiento (ANALYZE / VACUUM / REINDEX).

Embeddings reales (text-embedding-3-small), no vectores al azar: los al azar
no comparten la geometría del corpus y el recall o los vecinos cercanos no
significarían nada. Los textos salen de plantillas con rellenos al azar.

Todo cuelga de un documento sintético (document_type = 'synthetic_test',
chunk_type = 'synthetic'). Para limpiarlos (los chunks caen en cascada):

    DELETE FROM documents WHERE document_type = 'synthetic_test';

Costo: ~45 tokens por chunk → 30000 chunks ≈ 1,35 M tokens ≈ USD 0,03.

    uv run python -m scripts.insert_synthetic_chunks_s08 30000

Portado de scripts/insert_synthetic_chunks_s08.py del curso.
"""

import argparse
import asyncio
import random
import time

from sqlalchemy import select

from app.foundation.persistence.database import get_sessionmaker
from app.generation.rag.chunking.base import count_tokens
from app.generation.rag.embedding.embedder import OpenAIEmbedder, estimated_cost_usd
from app.generation.rag.store.models import ChunkRow, DocumentRow
from scripts.s08_common import require_embedder

SYNTHETIC_SOURCE_PATH = "synthetic::live-session-08"
SYNTHETIC_DOCUMENT_TYPE = "synthetic_test"
SYNTHETIC_CHUNK_TYPE = "synthetic"
BATCH_SIZE = 500  # textos embebidos + filas insertadas por transacción

TEMPLATES = [
    (
        "Component: {feature} for the {sector} sector. Implementation of {detail} "
        "using {tech}. Complexity: {complexity}. Estimated hours: {hours}."
    ),
    (
        "Backend service for {feature} in a {sector} platform, built with {tech}. "
        "Covers {detail}. Estimated effort: {hours} hours."
    ),
    (
        "Integration module connecting {feature} with external providers for "
        "{sector} clients. Stack: {tech}. Scope includes {detail}."
    ),
    (
        "Data pipeline for {feature} supporting {sector} operations: {detail}. "
        "Technologies: {tech}. Sized at {hours} hours, {complexity} complexity."
    ),
    (
        "Frontend dashboard exposing {feature} to {sector} users. {detail} "
        "rendered with {tech}. Estimated at {hours} hours."
    ),
]
FEATURES = [
    "OAuth 2.0 authentication",
    "payment reconciliation",
    "fraud scoring",
    "inventory forecasting",
    "appointment scheduling",
    "document ingestion",
    "real-time telemetry",
    "notification delivery",
    "customer onboarding",
    "audit logging",
    "report generation",
    "search indexing",
]
SECTORS = ["finance", "ecommerce", "healthcare", "industrial"]
TECHS = [
    "ruby_on_rails and postgresql",
    "python and fastapi",
    "java and spring",
    "node and express",
    "elixir and phoenix",
    "go and grpc",
]
DETAILS = [
    "token lifecycle, refresh flows and rate limiting",
    "batch jobs with retry queues and dead-letter handling",
    "webhook fan-out with signature verification",
    "schema validation and incremental loading",
    "role-based access control and session management",
    "metrics aggregation with alerting thresholds",
]
COMPLEXITIES = ["low", "medium", "high"]


def synthetic_text(rng: random.Random, sequence: int) -> str:
    return (
        rng.choice(TEMPLATES).format(
            feature=rng.choice(FEATURES),
            sector=rng.choice(SECTORS),
            tech=rng.choice(TECHS),
            detail=rng.choice(DETAILS),
            complexity=rng.choice(COMPLEXITIES),
            hours=rng.randint(8, 320),
        )
        + f" [synthetic #{sequence}]"
    )


async def synthetic_document_id(session) -> int:
    statement = select(DocumentRow.id).where(
        DocumentRow.source_path == SYNTHETIC_SOURCE_PATH
    )
    document_id = (await session.execute(statement)).scalar_one_or_none()
    if document_id is not None:
        return document_id
    document = DocumentRow(
        source_path=SYNTHETIC_SOURCE_PATH,
        document_type=SYNTHETIC_DOCUMENT_TYPE,
        metadata_={"source": "live_session_test"},
    )
    session.add(document)
    await session.flush()
    return document.id


async def insert_batch(
    embedder: OpenAIEmbedder, rng: random.Random, start: int, size: int
) -> int:
    """Genera, embebe y guarda un lote en una transacción. Devuelve los tokens."""
    texts = [synthetic_text(rng, start + offset) for offset in range(size)]
    vectors = await asyncio.to_thread(embedder.embed_texts, texts)
    async with get_sessionmaker()() as session, session.begin():
        document_id = await synthetic_document_id(session)
        session.add_all(
            ChunkRow(
                document_id=document_id,
                chunk_type=SYNTHETIC_CHUNK_TYPE,
                content=text,
                embedding=vector,
                metadata_={
                    "source": "live_session_test",
                    "chunk_id": f"synthetic::{start + i}",
                },
            )
            for i, (text, vector) in enumerate(zip(texts, vectors, strict=True))
        )
    return sum(count_tokens(text) for text in texts)


async def insert_synthetic(count: int, seed: int | None) -> None:
    embedder = require_embedder()
    rng = random.Random(seed)
    started, tokens, inserted = time.perf_counter(), 0, 0
    batch = 10 if count <= 200 else BATCH_SIZE
    while inserted < count:
        size = min(batch, count - inserted)
        tokens += await insert_batch(embedder, rng, inserted, size)
        inserted += size
        print(
            f"  {inserted}/{count} chunks insertados ({time.perf_counter() - started:.0f}s)"
        )
    print(
        f"\nListo: {inserted} chunks sintéticos en {time.perf_counter() - started:.1f}s · "
        f"{tokens} tokens embebidos · costo estimado USD {estimated_cost_usd(tokens):.4f}"
    )
    print("Limpieza: DELETE FROM documents WHERE document_type = 'synthetic_test';")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chunks sintéticos con embeddings reales."
    )
    parser.add_argument("count", type=int, nargs="?", default=100)
    parser.add_argument("--seed", type=int, default=None, help="Semilla (reproducible)")
    args = parser.parse_args(argv)
    if args.count <= 0:
        parser.error("count tiene que ser positivo")
    asyncio.run(insert_synthetic(args.count, args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
