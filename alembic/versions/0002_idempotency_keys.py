"""Tabla de idempotencia de la Sesión 9.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11

Una fila por Idempotency-Key: el hash del pedido (para detectar la misma key
con otro cuerpo) y la respuesta ya calculada. Va en Postgres porque es lo que
el proyecto ya tiene: el curso usa Redis, que acá no está en el stack.
"""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "idempotency_keys",
        sa.Column("key", sa.String(128), primary_key=True),
        sa.Column("scope", sa.String(50), nullable=False),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("response", postgresql.JSONB, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    # Para borrar las vencidas con un DELETE ... WHERE created_at < ... sin scan.
    op.create_index(
        "ix_idempotency_keys_created_at", "idempotency_keys", ["created_at"]
    )


def downgrade() -> None:
    op.drop_index("ix_idempotency_keys_created_at", table_name="idempotency_keys")
    op.drop_table("idempotency_keys")
