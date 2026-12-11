"""Rate limiting por API key (slowapi) de los routers de la Sesión 9.

La identidad es la API key, no la IP: varios clientes detrás del mismo NAT no
comparten cupo, y un cliente no esquiva su límite rotando IPs. El bucket usa un
hash de la key: el secreto no queda como clave del almacenamiento del limiter.

Límites por router en la configuración (`RATE_LIMIT_*`). La 429 trae
`Retry-After`, para que un cliente bien hecho espere en vez de martillar.

Almacenamiento en memoria del proceso: alcanza con un worker. Con varios
workers o réplicas, cada uno cuenta por su lado (el límite real se multiplica)
y hay que pasar a un storage compartido (`storage_uri` de slowapi con Redis).

Basado en app/api/rate_limiting.py del curso (session_09_live).
"""

import hashlib

import structlog
from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.api.security import API_KEY_HEADER
from app.config import settings

logger = structlog.get_logger()

RETRY_AFTER_SECONDS = 60


def api_key_bucket(request: Request) -> str:
    """El cupo es por API key (hasheada); sin key, por IP."""
    key = request.headers.get(API_KEY_HEADER)
    if key:
        return "key:" + hashlib.sha256(key.encode()).hexdigest()[:16]
    return "ip:" + get_remote_address(request)


limiter = Limiter(key_func=api_key_bucket, enabled=settings.rate_limit_enabled)


def rate_limit_exceeded_handler(
    request: Request, exc: RateLimitExceeded
) -> JSONResponse:
    logger.warning(
        "rate_limit_exceeded", path=request.url.path, limit=str(exc.limit.limit)
    )
    return JSONResponse(
        status_code=429,
        content={
            "detail": "Superaste el límite de pedidos.",
            "limit": str(exc.limit.limit),
            "retry_after_seconds": RETRY_AFTER_SECONDS,
        },
        headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
    )
