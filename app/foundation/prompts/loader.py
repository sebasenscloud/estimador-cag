from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.domain.schemas import (
    LOW_CONFIDENCE_PCT,
    OUT_OF_SCOPE_PREFIX,
    PROJECT_TYPE_LABELS,
    EstimationRequest,
)
from app.generation.conversation.models import ProjectMetadata

PROMPTS_DIR = Path(__file__).parent


class PromptVersionNotFoundError(LookupError):
    """La versión de prompt pedida no existe para esa familia de prompts."""


def available_versions(family: str = "estimation") -> list[str]:
    return sorted(
        path.name for path in (PROMPTS_DIR / family).iterdir() if path.is_dir()
    )


@lru_cache
def _get_environment(version: str, family: str = "estimation") -> Environment:
    if version not in available_versions(family):
        raise PromptVersionNotFoundError(
            f"No existe la versión de prompt '{version}' para '{family}'. "
            f"Versiones disponibles: {', '.join(available_versions(family))}"
        )

    return Environment(
        loader=FileSystemLoader(PROMPTS_DIR / family / version),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_estimation_prompt(
    request: EstimationRequest,
    version: str = "v1",
    project_metadata: ProjectMetadata | None = None,
    tier: str = "default",
    critic_feedback=None,
) -> tuple[str, str]:
    """Devuelve (system, user) renderizados con la versión de prompt indicada.

    `project_metadata` son los hechos conocidos de la sesión; sin sesión, o en
    el primer turno, el bloque <project_metadata> queda vacío.
    """
    environment = _get_environment(version)
    context = {
        "description": request.description.strip(),
        "project_type": request.project_type.value,
        "project_type_label": PROJECT_TYPE_LABELS[request.project_type],
        "detail_level": request.detail_level.value,
        "output_format": request.output_format.value,
        "low_confidence_pct": LOW_CONFIDENCE_PCT,
        "out_of_scope_prefix": OUT_OF_SCOPE_PREFIX,
        "project_metadata": project_metadata or ProjectMetadata(),
        # Solo lo usa v2 (bloque <audience>); v1 lo ignora.
        "tier": tier,
        # Solo lo usa v3: feedback del crítico en el modo Actor-Critic-Boss. Si es
        # None, Jinja no agrega el bloque: cero ramas en Python.
        "critic_feedback": critic_feedback,
    }

    system = environment.get_template("system.j2").render(**context).strip()
    user = environment.get_template("user.j2").render(**context).strip()
    return system, user


def render_critic_prompt(
    transcript: str,
    metadata: ProjectMetadata,
    tier: str,
    result,
    detail_level: str,
    version: str = "v1",
) -> tuple[str, str]:
    """Prompt del crítico del ACB: el criterio vive en el prompt, el formato
    lo valida Instructor (CriticFeedback)."""
    environment = _get_environment(version, family="critic")
    context = {
        "transcript": transcript.strip(),
        "metadata": metadata,
        "tier": tier,
        "result": result,
        "detail_level": detail_level,
        "out_of_scope_prefix": OUT_OF_SCOPE_PREFIX,
    }
    system = environment.get_template("system.j2").render(**context).strip()
    user = environment.get_template("user.j2").render(**context).strip()
    return system, user


def render_metadata_extraction_prompt(
    current: ProjectMetadata, version: str = "v1"
) -> tuple[str, str]:
    """Prompt del extractor: (system, encabezado del mensaje user).

    El resto del mensaje user lo arma el servicio con el contenido del turno
    (transcripción y adjuntos) y la estimación que devolvió el modelo.
    """
    environment = _get_environment(version, family="metadata_extraction")
    context = {"project_metadata": current}
    system = environment.get_template("system.j2").render(**context).strip()
    user = environment.get_template("user.j2").render(**context).strip()
    return system, user


def render_summary_prompt(
    previous_summary: str, turns: list, max_chars: int, version: str = "v1"
) -> tuple[str, str]:
    """Prompt del summarizer: el resumen actual y los turnos que salen de la ventana."""
    environment = _get_environment(version, family="conversation_summary")
    context = {
        "previous_summary": previous_summary,
        "turns": turns,
        "max_chars": max_chars,
    }
    system = environment.get_template("system.j2").render(**context).strip()
    user = environment.get_template("user.j2").render(**context).strip()
    return system, user


def render_query_reformulation_prompt(sectors: list[str], version: str = "v1") -> str:
    """System prompt del reformulador (Sesión 9): transcripción → EstimationQuery.

    `sectors` son los valores válidos del corpus: el prompt los enumera para
    que el modelo elija uno o null, nunca un sector inventado.
    """
    environment = _get_environment(version, family="query_reformulation")
    return environment.get_template("system.j2").render(sectors=sectors).strip()


def render_query_rewrite_prompt(version: str = "v1") -> str:
    """System prompt del fallback: reescritura libre en una sola consulta."""
    environment = _get_environment(version, family="query_reformulation")
    return environment.get_template("rewrite.j2").render().strip()


def render_rag_generation_prompt(
    query, context: str, feedback: str | None = None, version: str = "v1"
) -> tuple[str, str]:
    """Prompt del generador RAG (Sesión 9): (system, user).

    El system fija las reglas de fundamentación; el user trae el brief, el
    contexto ensamblado y, al final, repite la regla de «insuficiente» (los
    modelos atienden más al final). `feedback` es la corrección de un
    reintento (citas inventadas o incoherencia).
    """
    environment = _get_environment(version, family="rag_generation")
    system = environment.get_template("system.j2").render().strip()
    user = (
        environment.get_template("user.j2")
        .render(query=query, context=context, feedback=feedback)
        .strip()
    )
    return system, user
