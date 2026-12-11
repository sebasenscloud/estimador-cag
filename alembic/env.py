"""Entorno de Alembic (plantilla async), Sesión 8.

Dos ajustes sobre la plantilla:

1. La URL sale de `settings.database_url` (DATABASE_URL del .env), no de
   alembic.ini: una sola fuente de verdad para la app y las migraciones.
2. Se registra el tipo `vector` de pgvector en el dialecto. Sin esto, al
   reflejar la base Alembic no reconoce las columnas `vector` y `alembic
   check` / autogenerate producen migraciones inconsistentes.

`target_metadata` es la metadata de los modelos ORM: contra eso compara
`alembic check`.
"""

import asyncio
from logging.config import fileConfig

import pgvector.sqlalchemy
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context
from app.config import settings
from app.foundation.persistence.database import Base
from app.generation.rag import idempotency  # noqa: F401 — registra idempotency_keys
from app.generation.rag.store import models  # noqa: F401 — registra las tablas

config = context.config
config.set_main_option("sqlalchemy.url", settings.database_url)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Modo offline: genera el SQL sin conectarse (alembic upgrade --sql)."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    connection.dialect.ischema_names["vector"] = pgvector.sqlalchemy.Vector
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
