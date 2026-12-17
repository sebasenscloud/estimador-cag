"""Validación posterior a la generación (Sesión 9).

El prompt pide citar solo ids existentes, no dar números con «insufficient» y
que el total sume las tareas. Pedirlo no lo garantiza: esto lo verifica.

Tres chequeos con tres políticas distintas, según quién puede arreglarlo:

- **Citas inventadas** (`validate_citations`): solo el modelo sabe qué quiso
  citar → un reintento con feedback; si persisten, se quitan y la confianza
  baja a `low` (nunca se devuelve una cita que apunta a nada).
- **Incoherencia de «insufficient»** (`check_coherence`): tampoco se puede
  adivinar si sobran los números o sobra el «insufficient» → un reintento; si
  persiste, error.
- **Total que no suma** (`reconcile_totals`): es aritmética, la arregla el
  código sin gastar otra llamada. El total declarado se guarda para medirlo.

Basado en app/generation/rag/validation.py del curso (session_09_live).
"""

from app.generation.rag.schemas import Estimate


def cited_ids(estimate: Estimate) -> set[int]:
    """Todos los ids citados: los globales y los de cada tarea."""
    ids = {citation.source_id for citation in estimate.sources}
    for module in estimate.modules:
        for task in module.tasks:
            ids.update(task.sources)
    return ids


def validate_citations(estimate: Estimate, valid_ids: set[int]) -> list[int]:
    """Ids citados que no están en el contexto (vacío = limpio).

    `valid_ids` son las fuentes que el modelo VIO (las que sobrevivieron al
    recorte), no las recuperadas: citar algo recortado también es inventar.
    """
    return sorted(cited_ids(estimate) - valid_ids)


def drop_citations(estimate: Estimate, invalid_ids: set[int]) -> Estimate:
    """Copia de la estimación sin las citas a `invalid_ids`."""
    modules = [
        module.model_copy(
            update={
                "tasks": [
                    task.model_copy(
                        update={
                            "sources": [i for i in task.sources if i not in invalid_ids]
                        }
                    )
                    for task in module.tasks
                ]
            }
        )
        for module in estimate.modules
    ]
    sources = [c for c in estimate.sources if c.source_id not in invalid_ids]
    return estimate.model_copy(update={"modules": modules, "sources": sources})


def check_coherence(estimate: Estimate) -> bool:
    """`insufficient` va sin números, sin módulos y con explicación; el resto, con tareas."""
    if estimate.confidence == "insufficient":
        return (
            estimate.total_engineer_days is None
            and estimate.duration_weeks is None
            and not estimate.modules
            and bool(estimate.insufficient_context_explanation)
        )
    return any(module.tasks for module in estimate.modules)


def reconcile_totals(estimate: Estimate) -> tuple[Estimate, int | None]:
    """Fija `total_engineer_days` a la suma de las tareas.

    Devuelve la estimación corregida y el total que había declarado el modelo
    si no coincidía (None si ya estaba bien o si es `insufficient`).
    """
    if estimate.confidence == "insufficient":
        return estimate, None
    total = estimate.tasks_engineer_days
    if estimate.total_engineer_days == total:
        return estimate, None
    declared = estimate.total_engineer_days
    return estimate.model_copy(update={"total_engineer_days": total}), declared
