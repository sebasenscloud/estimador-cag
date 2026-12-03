"""Sanity check de embeddings: similitud coseno entre dos textos.

Embebe dos textos con text-embedding-3-small y calcula la similitud coseno a
mano (app/generation/rag/analysis/similarity.py, solo stdlib). Sirve para ganar intuición antes de
chunkear: ¿qué tan "cerca" quedan dos frases que dicen lo mismo con otras
palabras? Cuesta fracciones de centavo.

    uv run python -m scripts.compare \\
        --text-a "OAuth 2.0 authentication backend for fintech" \\
        --text-b "JWT-based authorization service for banking app"

Portado de scripts/compare.py del curso.
"""

import argparse
import sys

from app.generation.rag.analysis.similarity import cosine_similarity
from app.generation.rag.embedding.embedder import MissingOpenAIKeyError, OpenAIEmbedder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Similitud coseno entre dos textos.")
    parser.add_argument("--text-a", required=True)
    parser.add_argument("--text-b", required=True)
    parser.add_argument(
        "--dimensions", type=int, default=None, help="Matryoshka, ej. 768"
    )
    args = parser.parse_args(argv)

    try:
        embedder = OpenAIEmbedder(dimensions=args.dimensions)
    except MissingOpenAIKeyError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    vector_a, vector_b = embedder.embed_texts([args.text_a, args.text_b])
    print(f"Texto A: {args.text_a}")
    print(f"Texto B: {args.text_b}")
    print(f"Dimensiones: {len(vector_a)}")
    print(f"Similitud coseno: {cosine_similarity(vector_a, vector_b):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
