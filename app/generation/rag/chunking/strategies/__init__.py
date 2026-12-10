"""Las siete estrategias de chunking para comparar (Sesión 7).

El chunker estructural (el de producción) vive en chunking/structural.py.
`build_chunkers` arma las que se pidan; las que llaman a una API necesitan su
clave (semantic: OpenAI; propositional y contextual: la de LLM_MODEL).
"""

from app.generation.rag.chunking.base import Chunker
from app.generation.rag.chunking.strategies.contextual_retrieval import (
    ContextualRetrievalChunker,
)
from app.generation.rag.chunking.strategies.fixed_size import FixedSizeChunker
from app.generation.rag.chunking.strategies.hierarchical import HierarchicalChunker
from app.generation.rag.chunking.strategies.propositional import PropositionalChunker
from app.generation.rag.chunking.strategies.recursive import RecursiveChunker
from app.generation.rag.chunking.strategies.semantic import SemanticChunker
from app.generation.rag.chunking.strategies.sentence_window import SentenceWindowChunker
from app.generation.rag.chunking.structural import JSONStructuralChunker
from app.generation.rag.embedding.embedder import OpenAIEmbedder

# Sin llamadas extra al chunkear (solo los embeddings para comparar).
LOCAL_STRATEGIES = (
    "structural",
    "fixed_size",
    "recursive",
    "sentence_window",
    "hierarchical",
)
# Llaman a una API durante la ingesta: tienen costo propio.
API_STRATEGIES = ("semantic", "propositional", "contextual_retrieval")
ALL_STRATEGIES = LOCAL_STRATEGIES + API_STRATEGIES


def build_chunkers(names: list[str], embedder: OpenAIEmbedder) -> list[Chunker]:
    """Instancia las estrategias pedidas. Nombre desconocido → KeyError."""
    factories = {
        "structural": JSONStructuralChunker,
        "fixed_size": FixedSizeChunker,
        "recursive": RecursiveChunker,
        "sentence_window": SentenceWindowChunker,
        "hierarchical": HierarchicalChunker,
        "semantic": lambda: SemanticChunker(embedder),
        "propositional": PropositionalChunker,
        "contextual_retrieval": ContextualRetrievalChunker,
    }
    return [factories[name]() for name in names]


__all__ = [
    "ALL_STRATEGIES",
    "API_STRATEGIES",
    "LOCAL_STRATEGIES",
    "ContextualRetrievalChunker",
    "FixedSizeChunker",
    "HierarchicalChunker",
    "PropositionalChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "SentenceWindowChunker",
    "build_chunkers",
]
