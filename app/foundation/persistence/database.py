"""Motor async de SQLAlchemy y fábrica de sesiones.

- Base: la clase declarativa de la que heredan todos los modelos ORM. Su
  `metadata` es la que Alembic compara contra la base (alembic check).
- get_engine / get_sessionmaker: perezosos y cacheados, así importar la app no
  abre conexiones (los tests que no tocan la base no necesitan Postgres).
- `expire_on_commit=False`: después del commit los objetos siguen legibles
  (el endpoint de ingesta devuelve el id del documento ya commiteado).
"""

from collections.abc import AsyncIterator
from functools import lru_cache

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


class Base(DeclarativeBase):
    pass


def server_settings() -> dict[str, str]:
    """Parámetros de Postgres que la app fija en cada conexión (asyncpg los
    manda al conectar). hnsw.ef_search solo si HNSW_EF_SEARCH está definido."""
    if settings.hnsw_ef_search is None:
        return {}
    return {"hnsw.ef_search": str(settings.hnsw_ef_search)}


@lru_cache
def get_engine() -> AsyncEngine:
    return create_async_engine(
        settings.database_url,
        pool_pre_ping=True,
        connect_args={"server_settings": server_settings()},
    )


@lru_cache
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(), expire_on_commit=False)


async def get_session() -> AsyncIterator[AsyncSession]:
    """Dependencia de FastAPI: una sesión por request. El commit lo decide quien
    la usa (una ingesta entera es UNA transacción)."""
    async with get_sessionmaker()() as session:
        yield session
