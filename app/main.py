import time

import structlog
from fastapi import FastAPI, Request
from slowapi.errors import RateLimitExceeded

from app.api import (
    embeddings,
    estimations,
    ingestion,
    rag_estimate,
    retrieval,
    search,
    sessions,
)
from app.api.rate_limiting import limiter, rate_limit_exceeded_handler
from app.config import settings
from app.logging_config import configure_logging

configure_logging(settings.log_level, json_logs=settings.app_env == "production")
logger = structlog.get_logger()

app = FastAPI(title="Estimador CAG")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)

app.include_router(estimations.router)
app.include_router(sessions.router)
app.include_router(ingestion.router)
app.include_router(embeddings.router)
app.include_router(search.router)
app.include_router(retrieval.router)
app.include_router(rag_estimate.router)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    logger.info(
        "http_request",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=round((time.perf_counter() - start) * 1000),
    )
    return response


@app.get("/")
def health():
    return {"status": "ok"}
