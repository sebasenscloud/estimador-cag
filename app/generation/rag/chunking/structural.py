"""Chunker estructural: confiar en la estructura del documento.

Un BudgetComponent → exactamente un Chunk. Sin solapamiento ni cortes por
tamaño: si una descripción es anormalmente larga, es un dato a mostrar
(token_count) y discutir, no a tapar.

El contexto del presupuesto padre se antepone a cada chunk (*contextual chunk
header*). Sin él, "Authentication backend" pierde de qué cliente y sector es:
el sanity check muestra que textos cortos y genéricos ("Backend services" /
"API development") quedan engañosamente cerca en el espacio de embeddings.

render_component_text y serialize_budget los reusan las demás estrategias, así
todas chunkean la MISMA representación textual del corpus.

Portado de app/generation/rag/chunking/structural.py del curso.
"""

import time

from app.generation.rag.chunking.base import Chunker, count_tokens, emit_chunking_done
from app.generation.rag.schemas import Budget, BudgetComponent, Chunk


def render_component_text(budget: Budget, component: BudgetComponent) -> str:
    """Encabezado con el contexto padre + detalle del componente: lo que se embebe.

    La línea `Module:` aparece solo si el componente la trae (tareas de la
    Sesión 9), así el texto de los presupuestos de la Sesión 8 no cambia.
    """
    module_line = f"Module: {component.module}\n" if component.module else ""
    return (
        f"[Project: {budget.project_summary}]\n"
        f"[Client sector: {budget.client_metadata.sector} | "
        f"Year: {budget.year} | Main tech: {budget.main_technology}]\n"
        "\n"
        f"{module_line}"
        f"Component: {component.name}\n"
        f"Description: {component.description}\n"
        f"Tech stack: {', '.join(component.tech_stack)}\n"
        f"Complexity: {component.complexity}\n"
        f"Estimated hours: {component.estimated_hours}"
    )


def serialize_budget(budget: Budget) -> str:
    """El presupuesto entero como un texto (encabezado + cada componente).

    Para las estrategias que parten el documento completo en lugar de iterar
    componentes (recursive, semantic, el nivel padre de hierarchical).
    """
    header = (
        f"[Project: {budget.project_summary}]\n"
        f"[Client: {budget.client_metadata.name} | "
        f"Sector: {budget.client_metadata.sector} | Year: {budget.year} | "
        f"Main tech: {budget.main_technology}]"
    )
    blocks = [header] + [
        f"Component: {c.name}\n"
        f"Description: {c.description}\n"
        f"Tech stack: {', '.join(c.tech_stack)}\n"
        f"Complexity: {c.complexity}\n"
        f"Estimated hours: {c.estimated_hours}"
        for c in budget.components
    ]
    return "\n\n".join(blocks)


def component_metadata(budget: Budget, component: BudgetComponent) -> dict:
    """Metadata filtrable que viaja con un chunk de componente (no se embebe)."""
    metadata = {
        "budget_id": budget.budget_id,
        "component_id": component.component_id,
        "client_sector": budget.client_metadata.sector,
        "main_technology": budget.main_technology,
        "year": budget.year,
        "complexity": component.complexity,
        "estimated_hours": component.estimated_hours,
    }
    if component.module:
        metadata["module"] = component.module
    return metadata


class JSONStructuralChunker(Chunker):
    strategy_name = "structural"

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        began = time.perf_counter()
        chunks = [
            self._chunk_component(budget, component)
            for budget in budgets
            for component in budget.components
        ]
        self.last_extra_api_calls = 0
        self.last_extra_cost_usd = 0.0
        emit_chunking_done(
            strategy=self.strategy_name,
            chunks=chunks,
            n_input_documents=len(budgets),
            latency_ms=(time.perf_counter() - began) * 1000,
        )
        return chunks

    def _chunk_component(self, budget: Budget, component: BudgetComponent) -> Chunk:
        text = render_component_text(budget, component)
        return Chunk(
            chunk_id=f"{budget.budget_id}::{component.component_id}",
            text=text,
            metadata=component_metadata(budget, component),
            token_count=count_tokens(text),
        )
