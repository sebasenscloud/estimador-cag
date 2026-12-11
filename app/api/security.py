"""Autenticación por API key de los routers de la Sesión 9.

Una key por router (`RETRIEVAL_API_KEY`, `ESTIMATE_API_KEY`): quien tiene la de
búsqueda no puede estimar, y al revés. Se revocan por separado.

- Comparación con `secrets.compare_digest` (tiempo constante), nunca con `==`:
  `==` corta en el primer carácter distinto y el tiempo de respuesta filtra
  cuánto del prefijo era correcto.
- Sin key configurada en el servidor → 503, no 200: un router que cuesta
  dinero queda cerrado por defecto, nunca abierto por olvido.

Basado en app/api/security.py del curso (session_09_live).
"""

import secrets
from typing import Annotated

import structlog
from fastapi import Header, HTTPException, status

from app.config import settings

logger = structlog.get_logger()

API_KEY_HEADER = "X-API-Key"
ApiKeyHeader = Annotated[str | None, Header(alias=API_KEY_HEADER)]


def verify_api_key(provided: str | None, expected: str | None, *, scope: str) -> None:
    if not expected:
        logger.error("api_key_not_configured", scope=scope)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"El servidor no tiene configurada la API key de {scope}.",
        )
    if not provided or not secrets.compare_digest(provided.encode(), expected.encode()):
        logger.warning("api_key_rejected", scope=scope, provided=bool(provided))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key inválida o ausente.",
            headers={"WWW-Authenticate": API_KEY_HEADER},
        )


async def require_retrieval_key(x_api_key: ApiKeyHeader = None) -> None:
    verify_api_key(x_api_key, settings.retrieval_api_key, scope="retrieval")


async def require_estimate_key(x_api_key: ApiKeyHeader = None) -> None:
    verify_api_key(x_api_key, settings.estimate_api_key, scope="estimate")
