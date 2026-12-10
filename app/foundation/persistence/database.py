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


@lru_cache
def get_engine() -> AsyncEngine:
    return create_async_engine(settings.database_url, pool_pre_ping=True)


@lru_cache
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(), expire_on_commit=False)


async def get_session() -> AsyncIterator[AsyncSession]:
    """Dependencia de FastAPI: una sesión por request. El commit lo decide quien
    la usa (una ingesta entera es UNA transacción)."""
    async with get_sessionmaker()() as session:
        yield session
