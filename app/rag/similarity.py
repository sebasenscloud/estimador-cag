"""Similitud entre vectores, solo con la biblioteca estándar (sin numpy).

La similitud coseno mide el ángulo entre dos vectores, no su largo: es el
producto punto dividido por el producto de las normas L2. Va de -1 a 1; en
embeddings de texto, en la práctica, de ~0 (no relacionados) a 1 (iguales).

Portado de app/generation/rag/analysis/similarity.py del curso.
"""

import math


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"los vectores tienen distinta dimensión: {len(a)} y {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def percentile(values: list[int | float], pct: float) -> float:
    """Percentil con interpolación lineal (pct de 0 a 100). Lista vacía → 0."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100) * (len(ordered) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)
