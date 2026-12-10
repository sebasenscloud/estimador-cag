"""Cliente Streamlit del estimador: una conversación por sesión.

Al cargar la página se crea una sesión en el servicio IA (POST /sessions) y el
session_id se guarda en st.session_state. Cada envío va a
POST /sessions/{session_id}/estimate como multipart/form-data (transcripción,
campos tipados y adjuntos). El panel lateral muestra el project_metadata
(la memoria) separado de la conversación (el historial).
"""

import httpx
import streamlit as st
from pydantic import ValidationError

from app.config import settings
from app.domain.schemas import (
    DETAIL_LEVEL_LABELS,
    OUTPUT_FORMAT_LABELS,
    PROJECT_TYPE_LABELS,
    DetailLevel,
    EstimationRequest,
    EstimationResult,
    OutputFormat,
    ProjectType,
    SessionEstimationResponse,
)
from app.domain.schemas.critic import BossTrace
from app.generation.conversation.models import ProjectMetadata

SESSIONS_URL = f"{settings.estimator_api_url}/api/v1/sessions"

ATTACHMENT_MIME_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


MODE_LABELS = {
    "actor": "Actor (1 llamada)",
    "acb": "Actor-Critic-Boss (2-7 llamadas, auditado)",
}

TIER_LABELS = {
    "auto": "Auto (se deduce del contexto)",
    "executive": "Executive (sponsor, dirección)",
    "pm": "PM (jefe de proyecto)",
    "developer": "Developer (tech lead)",
    "default": "Default (audiencia mixta)",
}


def create_session() -> str:
    response = httpx.post(SESSIONS_URL, timeout=10)
    response.raise_for_status()
    return response.json()["session_id"]


def send_turn(
    session_id: str,
    request: EstimationRequest,
    files: list,
    tier: str = "auto",
    acb: bool = False,
) -> SessionEstimationResponse:
    """Manda un turno como multipart/form-data y valida la respuesta tipada.

    tier "auto" no manda el campo (lo resuelve el servicio); otro valor es el
    override humano.
    """
    data = {
        "transcript": request.description,
        "project_type": request.project_type.value,
        "detail_level": request.detail_level.value,
        "output_format": request.output_format.value,
    }
    if tier != "auto":
        data["tier"] = tier
    response = httpx.post(
        f"{SESSIONS_URL}/{session_id}/{'estimate-acb' if acb else 'estimate'}",
        data=data,
        files=[
            (
                "attachments",
                (
                    file.name,
                    file.getvalue(),
                    ATTACHMENT_MIME_TYPES.get(file.name.rsplit(".", 1)[-1].lower(), ""),
                ),
            )
            for file in files
        ],
        timeout=settings.estimator_api_timeout,
    )
    response.raise_for_status()
    return SessionEstimationResponse.model_validate(response.json())


def error_detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        return response.text
    if isinstance(detail, list):
        return "; ".join(item.get("msg", str(item)) for item in detail)
    return str(detail)


def euros(amount: int) -> str:
    return f"{amount:,} €".replace(",", ".")


def start_new_conversation() -> None:
    """Pide una sesión nueva y resetea todo el estado de la conversación."""
    st.session_state.turns = []
    st.session_state.project_metadata = ProjectMetadata()
    st.session_state.last_attachments = []
    st.session_state.metadata_log = []
    st.session_state.last_tier = None
    try:
        st.session_state.session_id = create_session()
        st.session_state.session_error = None
    except httpx.HTTPError:
        st.session_state.session_id = None
        st.session_state.session_error = (
            f"No se pudo crear la sesión en {settings.estimator_api_url}. "
            "¿Está corriendo el servicio IA? Inicialo con: "
            "`uv run uvicorn app.main:app --reload`"
        )


def render_acb_trace(trace: BossTrace) -> None:
    """Traza desplegable del Actor-Critic-Boss bajo el resultado."""
    title = (
        f"Traza Actor-Critic-Boss · final: {trace.final_decision} · "
        f"{trace.iterations_run} ronda(s)"
    )
    with st.expander(title):
        for item in trace.iterations:
            st.markdown(
                f"**Ronda {item.iteration}** · crítico: `{item.critic_verdict}` "
                f"(confianza {item.critic_confidence}) → Boss: `{item.decision_after}`"
            )
            for issue in item.issue_summary:
                st.caption(issue)


def render_estimation(result: EstimationResult, output_format: OutputFormat) -> None:
    """Dibuja los datos estructurados según el formato elegido."""
    if result.is_out_of_scope:
        # Respuesta degradada por el output guardrail (política FILTER).
        st.warning(result.summary)
        st.caption(f"Confianza: {result.confidence_pct} %. Siguiente paso sugerido:")
        for phase in result.phases:
            st.markdown(f"- **{phase.name}:** {phase.description}")
        return

    weeks_column, cost_column, confidence_column = st.columns(3)
    weeks_column.metric("Duración total", f"{result.total_duration_weeks} semanas")
    cost_column.metric("Costo total", euros(result.total_cost_eur))
    confidence_column.metric("Confianza", f"{result.confidence_pct} %")
    st.write(result.summary)

    if output_format == OutputFormat.PHASES_TABLE:
        st.dataframe(
            [
                {
                    "Fase": phase.name,
                    "Semanas": phase.duration_weeks,
                    "Costo": euros(phase.cost_eur),
                    "Confianza": f"{phase.confidence_pct} %",
                    "Descripción": phase.description,
                }
                for phase in result.phases
            ],
            hide_index=True,
        )
    elif output_format == OutputFormat.LINE_ITEMS:
        st.markdown(
            "\n".join(
                f"- **{phase.name}** ({phase.duration_weeks} sem., "
                f"{euros(phase.cost_eur)}, confianza {phase.confidence_pct} %): "
                f"{phase.description}"
                for phase in result.phases
            )
        )
    else:
        for number, phase in enumerate(result.phases, start=1):
            st.markdown(
                f"**{number}. {phase.name}.** {phase.description} Esta fase lleva "
                f"{phase.duration_weeks} semanas, cuesta {euros(phase.cost_eur)} "
                f"y la estimamos con una confianza del {phase.confidence_pct} %."
            )


def render_project_metadata(metadata: ProjectMetadata) -> None:
    if metadata == ProjectMetadata():
        st.caption("Vacía: se completa a medida que avanza la conversación.")
        return
    team = (
        f"{metadata.assumed_team_size} personas" if metadata.assumed_team_size else "—"
    )
    st.markdown(
        f"- **Proyecto:** {metadata.project_name or '—'}\n"
        f"- **Equipo asumido:** {team}\n"
        f"- **Tecnologías:** {', '.join(metadata.mentioned_technologies) or '—'}\n"
        f"- **Alcance acordado:** {metadata.agreed_scope or '—'}"
    )
    with st.expander("Ver JSON"):
        st.json(metadata.model_dump())


st.set_page_config(page_title="Estimador CAG", page_icon="🧮")
st.title("Estimador de proyectos de software")
st.caption(
    "Conversá sobre un proyecto: cada mensaje refina la estimación con la memoria "
    "de lo que ya se acordó."
)

# Al cargar la página (primera ejecución del script) se crea la sesión.
if "session_id" not in st.session_state:
    start_new_conversation()

if st.session_state.session_error:
    st.error(st.session_state.session_error)
    if st.button("Reintentar"):
        start_new_conversation()
        st.rerun()
    st.stop()

for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(turn["transcript"])
        if turn["attachments"]:
            st.caption("📎 " + ", ".join(turn["attachments"]))
    with st.chat_message("assistant"):
        render_estimation(turn["result"], turn["output_format"])
        if turn.get("acb"):
            render_acb_trace(turn["acb"])

with st.form("turn_form", clear_on_submit=True):
    transcript = st.text_area(
        "Transcripción o mensaje",
        height=150,
        max_chars=2000,
        placeholder="Ej.: El cliente necesita una app para reservar turnos...",
    )
    files = st.file_uploader(
        "Adjuntos (PDF o Word)",
        type=["pdf", "docx"],
        accept_multiple_files=True,
    )
    project_type = st.selectbox(
        "Tipo de proyecto",
        options=list(ProjectType),
        format_func=lambda option: PROJECT_TYPE_LABELS[ProjectType(option)],
    )
    detail_column, format_column = st.columns(2)
    detail_level = detail_column.selectbox(
        "Nivel de detalle",
        options=list(DetailLevel),
        index=1,
        format_func=lambda option: DETAIL_LEVEL_LABELS[DetailLevel(option)],
    )
    output_format = format_column.selectbox(
        "Formato de salida",
        options=list(OutputFormat),
        format_func=lambda option: OUTPUT_FORMAT_LABELS[OutputFormat(option)],
    )
    tier = st.selectbox(
        "Audiencia (tier)",
        options=list(TIER_LABELS),
        format_func=TIER_LABELS.get,
        help="Auto: se deduce del contexto (NDA, normativa, stack, tamaño del "
        "equipo). Otro valor fuerza el tier (override).",
    )
    mode = st.radio(
        "Modo de estimación",
        options=list(MODE_LABELS),
        format_func=MODE_LABELS.get,
        horizontal=True,
    )
    submitted = st.form_submit_button("Enviar", type="primary")

if submitted:
    try:
        request = EstimationRequest(
            description=transcript,
            project_type=project_type,
            detail_level=detail_level,
            output_format=output_format,
        )
    except ValidationError:
        st.warning("La transcripción tiene que tener entre 20 y 2000 caracteres.")
    else:
        try:
            with st.spinner("Estimando y actualizando la memoria del proyecto..."):
                response = send_turn(
                    st.session_state.session_id,
                    request,
                    files or [],
                    tier,
                    acb=mode == "acb",
                )
        except httpx.ConnectError:
            st.error(
                "No se pudo conectar con el servicio IA en "
                f"{settings.estimator_api_url}. ¿Está corriendo?"
            )
        except httpx.TimeoutException:
            st.error("El servicio IA tardó demasiado en responder. Probá de nuevo.")
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                st.error(
                    "La sesión ya no existe (el servicio se reinició y la memoria "
                    "vive en el proceso). Tocá «Nueva conversación» para empezar otra."
                )
            else:
                st.error(
                    f"El servicio IA respondió con error "
                    f"{error.response.status_code}: {error_detail(error.response)}"
                )
        else:
            st.session_state.turns.append(
                {
                    "transcript": request.description,
                    "attachments": [item.filename for item in response.attachments],
                    "result": response.result,
                    "output_format": request.output_format,
                    "acb": response.acb,
                }
            )
            st.session_state.project_metadata = response.project_metadata
            st.session_state.last_tier = (response.tier, response.tier_rule)
            st.session_state.last_attachments = response.attachments
            st.session_state.metadata_log.extend(response.metadata_changes)
            st.rerun()

with st.sidebar:
    st.header("Sesión")
    st.caption(f"`{st.session_state.session_id}`")
    st.metric("Turnos en la conversación", len(st.session_state.turns))
    if st.session_state.get("last_tier"):
        resolved, rule = st.session_state.last_tier
        st.markdown(f"**Tier resuelto:** {resolved} (`{rule}`)")
    if st.button("Nueva conversación"):
        start_new_conversation()
        st.rerun()

    st.subheader("Memoria del proyecto")
    st.caption(
        "project_metadata: hechos que se conservan aunque la ventana del "
        "historial descarte turnos viejos."
    )
    render_project_metadata(st.session_state.project_metadata)

    if st.session_state.metadata_log:
        with st.expander("Origen de cada hecho"):
            st.caption(
                "Auditoría: en qué turno se registró cada hecho y con qué entradas."
            )
            for change in st.session_state.metadata_log:
                previous = (
                    f" (antes: {change.previous})"
                    if change.previous is not None
                    else ""
                )
                st.markdown(
                    f"- **Turno {change.turn}** · `{change.field}` {change.action}: "
                    f"{change.value}{previous}  \n"
                    f"  _Fuentes: {', '.join(change.sources)}_"
                )

    if st.session_state.last_attachments:
        st.subheader("Adjuntos del último turno")
        for item in st.session_state.last_attachments:
            path = "camino A" if item.strategy == "multimodal" else "camino B"
            detail = (
                "enviado al modelo como archivo"
                if item.strategy == "multimodal"
                else f"{item.extracted_chars:,} caracteres extraídos"
            )
            st.markdown(
                f"- **{item.filename}**: `{item.tool}` ({path}), {detail}  \n"
                f"  _{item.reason}_"
            )
            if item.warning:
                st.warning(item.warning)

    st.caption(f"Servicio IA: {SESSIONS_URL}")
