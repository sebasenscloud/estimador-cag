"""Embedder de OpenAI: texto → vector.

Envuelve `text-embedding-3-small` (1536 dimensiones). Anthropic no tiene API
de embeddings, por eso este paso usa OpenAI (OPENAI_API_KEY), como el curso.

- Por lotes: el endpoint acepta una lista de textos, así que se manda de a
  BATCH_SIZE por llamada en lugar de una llamada por chunk (mucho menos
  latencia).
- Reintento con backoff exponencial solo ante rate limit; el resto de los
  errores sube.
- `dimensions` pide a OpenAI recortar el vector (Matryoshka): 768 en lugar de
  1536 ocupa la mitad con poca pérdida. None = dimensión nativa.

Portado de app/generation/rag/embedding/embedder.py del curso.
"""

import time
from collections.abc import Sequence

import structlog
from openai import OpenAI, RateLimitError

from app.config import settings
from app.generation.rag.schemas import Chunk, EmbeddedChunk

logger = structlog.get_logger()

MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
BATCH_SIZE = 100
# CAMBIA CON EL TIEMPO: text-embedding-3-small cuesta USD 0,02 por millón de
# tokens de entrada (una corrida sobre todo el corpus cuesta centavos).
PRICE_PER_MILLION_TOKENS_USD = 0.02
RETRY_BACKOFF_SECONDS = (1, 2, 4)


class MissingOpenAIKeyError(RuntimeError):
    pass


def estimated_cost_usd(total_tokens: int) -> float:
    return total_tokens / 1_000_000 * PRICE_PER_MILLION_TOKENS_USD


class OpenAIEmbedder:
    def __init__(
        self,
        client: OpenAI | None = None,
        model: str = MODEL,
        dimensions: int | None = None,
    ) -> None:
        if client is None:
            if not settings.openai_api_key:
                raise MissingOpenAIKeyError(
                    "Falta OPENAI_API_KEY en el .env: los embeddings usan OpenAI."
                )
            client = OpenAI(api_key=settings.openai_api_key)
        self._client = client
        self.model = model
        self.dimensions = dimensions

    def embed_one(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Vectores en el mismo orden que los textos, de a BATCH_SIZE por llamada."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = list(texts[start : start + BATCH_SIZE])
            began = time.perf_counter()
            vectors.extend(self._create(batch))
            logger.info(
                "embedding_batch_done",
                texts=len(batch),
                model=self.model,
                latency_ms=round((time.perf_counter() - began) * 1000, 1),
            )
        return vectors

    def embed_many(self, chunks: Sequence[Chunk]) -> list[EmbeddedChunk]:
        """Cada chunk con su vector, en el mismo orden."""
        vectors = self.embed_texts([chunk.text for chunk in chunks])
        return [
            EmbeddedChunk(**chunk.model_dump(), embedding=vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

    def _create(self, texts: list[str]) -> list[list[float]]:
        kwargs = {"model": self.model, "input": texts}
        if self.dimensions is not None:
            kwargs["dimensions"] = self.dimensions
        last_error: RateLimitError | None = None
        for wait in (0, *RETRY_BACKOFF_SECONDS):
            if wait:
                time.sleep(wait)
            try:
                response = self._client.embeddings.create(**kwargs)
                return [item.embedding for item in response.data]
            except RateLimitError as error:
                last_error = error
                logger.warning("embedding_rate_limited", retry_in_s=wait or 1)
        raise last_error
