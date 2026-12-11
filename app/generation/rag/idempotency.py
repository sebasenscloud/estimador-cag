"""Idempotencia de la estimación (Sesión 9).

Un cliente que no recibió la respuesta (timeout, corte de red) reintenta con
la misma `Idempotency-Key` y recibe la respuesta original, sin volver a pagar
el pipeline (2 o 3 llamadas al LLM).

- **Misma key, otro cuerpo → conflicto (409).** Si no, un cliente que reusa
  la key por error recibiría la estimación de OTRA transcripción. Por eso se
  guarda el hash del pedido (el curso no lo hace).
- **Solo se guardan las respuestas exitosas** (incluida «insufficient»): un
  error se puede reintentar y tiene que volver a correr.
- **TTL** (`IDEMPOTENCY_TTL_HOURS`): una key vencida se trata como nueva.
- **Postgres, no Redis** (el curso usa Redis, que acá no está en el stack):
  sobrevive reinicios y la comparten todos los workers.
- **Límite conocido:** dos pedidos simultáneos con la misma key corren los dos
  (el segundo no pisa al primero). Se evita reservando la key con un estado
  «processing» antes de correr el pipeline; con un cliente que reintenta
  después de un timeout no hace falta.
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import DateTime, String, func, select
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.orm import Mapped, mapped_column

from app.foundation.persistence.database import Base


class IdempotencyRow(Base):
    __tablename__ = "idempotency_keys"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    scope: Mapped[str] = mapped_column(String(50))
    request_hash: Mapped[str] = mapped_column(String(64))
    response: Mapped[dict] = mapped_column(JSONB)
    created_at = mapped_column(DateTime(timezone=True), server_default=func.now())


@dataclass(frozen=True)
class StoredResponse:
    request_hash: str
    response: dict


def request_hash(payload: dict) -> str:
    """Hash estable del cuerpo del pedido (claves ordenadas)."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


class IdempotencyStore:
    def __init__(self, session_factory, *, ttl: timedelta) -> None:
        self._session_factory = session_factory
        self._ttl = ttl

    async def get(self, key: str, *, scope: str) -> StoredResponse | None:
        """La respuesta guardada para `key`, si existe y no venció."""
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(IdempotencyRow).where(
                        IdempotencyRow.key == key,
                        IdempotencyRow.scope == scope,
                        IdempotencyRow.created_at > func.now() - self._ttl,
                    )
                )
            ).scalar_one_or_none()
        if row is None:
            return None
        return StoredResponse(request_hash=row.request_hash, response=row.response)

    async def put(
        self, key: str, *, scope: str, request_hash: str, response: dict
    ) -> None:
        """Guarda la respuesta; solo pisa una fila existente si ya venció."""
        statement = insert(IdempotencyRow).values(
            key=key, scope=scope, request_hash=request_hash, response=response
        )
        statement = statement.on_conflict_do_update(
            index_elements=[IdempotencyRow.key],
            set_={
                "scope": statement.excluded.scope,
                "request_hash": statement.excluded.request_hash,
                "response": statement.excluded.response,
                "created_at": func.now(),
            },
            where=IdempotencyRow.created_at <= func.now() - self._ttl,
        )
        async with self._session_factory() as session, session.begin():
            await session.execute(statement)
