"""Estimación RAG desde una transcripción (Sesión 9).

Cliente del servicio IA, como el chat del CAG: no importa el pipeline, solo
habla HTTP con la API. Dos modos:

- **Completo:** `POST /api/v1/estimate/from-transcript`, con Idempotency-Key
  derivada del texto (la misma transcripción no se paga dos veces).
- **Paso a paso:** las etapas (`reformulate` → `retrieval/search` → `assemble`
  → `generate`), mostrando cada artefacto intermedio: el brief, los chunks con
  su distancia, el bloque XML y la estimación.

Las API keys salen de la configuración (`ESTIMATE_API_KEY`,
`RETRIEVAL_API_KEY` del .env) y nunca se muestran.
"""

import hashlib
from pathlib import Path

import httpx
import streamlit as st

from app.config import settings

API = f"{settings.estimator_api_url}/api/v1"
EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "transcripts"
TIMEOUT = httpx.Timeout(180, connect=5)
CONFIDENCE_LABELS = {
    "high": "🟢 alta",
    "medium": "🟡 media",
    "low": "🟠 baja",
    "insufficient": "⚪ sin evidencia suficiente",
}


def headers(key: str | None, **extra: str) -> dict[str, str]:
    return {"X-API-Key": key or "", **extra}


def idempotency_key(transcript: str) -> str:
    """La misma transcripción → la misma key: repetir no vuelve a pagar."""
    return "st-" + hashlib.sha256(transcript.encode()).hexdigest()[:32]


def call(
    path: str, payload: dict, key: str | None, **extra_headers: str
) -> httpx.Response:
    response = httpx.post(
        f"{API}{path}",
        json=payload,
        headers=headers(key, **extra_headers),
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return response


def error_message(error: httpx.HTTPStatusError) -> str:
    status = error.response.status_code
    try:
        detail = error.response.json().get("detail")
    except ValueError:
        detail = error.response.text[:200]
    hints = {
        401: "API key inválida: revisá ESTIMATE_API_KEY / RETRIEVAL_API_KEY en el .env.",
        429: "Superaste el límite de pedidos: esperá un minuto.",
        503: "El servicio no tiene configurada la API key (o falta OPENAI_API_KEY).",
    }
    return f"Error {status}: {hints.get(status, detail)}"


def render_estimate(estimate: dict) -> None:
    st.subheader("Estimación")
    columns = st.columns(3)
    columns[0].metric("Confianza", CONFIDENCE_LABELS[estimate["confidence"]])
    total = estimate.get("total_engineer_days")
    columns[1].metric("Días de ingeniería", total if total is not None else "—")
    weeks = estimate.get("duration_weeks")
    columns[2].metric("Duración", f"{weeks} semanas" if weeks else "—")

    if estimate["confidence"] == "insufficient":
        st.info(
            estimate.get("insufficient_context_explanation")
            or "Sin evidencia suficiente."
        )
        return

    for module in estimate["modules"]:
        days = sum(task["engineer_days"] for task in module["tasks"])
        with st.expander(f"{module['name']} · {days} d"):
            st.table(
                [
                    {
                        "Tarea": task["name"],
                        "Días": task["engineer_days"],
                        "Fuentes": ", ".join(f"#{i}" for i in task["sources"])
                        or "supuesto",
                    }
                    for task in module["tasks"]
                ]
            )
    if estimate["assumptions"]:
        st.markdown("**Supuestos** (sin respaldo en el histórico)")
        for assumption in estimate["assumptions"]:
            st.markdown(f"- *{assumption['impact']}* · {assumption['description']}")
    if estimate["sources"]:
        st.markdown("**Fuentes citadas**")
        for source in estimate["sources"]:
            st.markdown(
                f"- `#{source['source_id']}` ({source['relevance']}): {source['used_for']}"
            )
    with st.expander("Razonamiento"):
        st.write(estimate["reasoning"])


def render_trace(trace: dict) -> None:
    st.subheader("Traza del pipeline")
    retrieval = trace["retrieval"]
    columns = st.columns(4)
    columns[0].metric("Chunks recuperados", retrieval["retrieved"])
    nearest = retrieval["nearest_distance"]
    columns[1].metric("Más cercano", f"{nearest:.3f}" if nearest is not None else "—")
    columns[2].metric("Llamadas al LLM", len(trace["llm_calls"]))
    cost = trace.get("cost_usd")
    columns[3].metric("Costo", f"US$ {cost:.4f}" if cost is not None else "—")
    st.bar_chart(trace["stages_ms"], x_label="etapa", y_label="ms", horizontal=True)
    notes = []
    if trace.get("declared_total") is not None:
        notes.append(
            f"el modelo declaró {trace['declared_total']} d y se corrigió a la suma"
        )
    if trace.get("citation_retry"):
        notes.append("hubo un reintento por citas inventadas")
    if trace.get("unrepaired_citations"):
        notes.append(f"citas quitadas: {trace['unrepaired_citations']}")
    if notes:
        st.caption("Validación: " + "; ".join(notes) + ".")
    with st.expander("Brief y texto de búsqueda"):
        st.json(trace["query"])
        st.code(trace["search_text"], language=None)


st.set_page_config(page_title="RAG desde transcripción", page_icon="📚")
st.title("Estimación RAG desde una transcripción")
st.caption(
    "Cada número cita presupuestos históricos recuperados del corpus; lo que no "
    "tiene respaldo se declara como supuesto."
)

with st.sidebar:
    st.markdown("**API keys**")
    st.write(
        "Estimación:",
        "✅" if settings.estimate_api_key else "❌ falta ESTIMATE_API_KEY",
    )
    st.write(
        "Retrieval:",
        "✅" if settings.retrieval_api_key else "❌ falta RETRIEVAL_API_KEY",
    )

examples = {path.stem: path for path in sorted(EXAMPLES.glob("0*.txt"))}
choice = st.selectbox("Ejemplo", ["(pegar el mío)", *examples])
default = examples[choice].read_text() if choice in examples else ""
transcript = st.text_area("Transcripción de la reunión", value=default, height=220)
mode = st.radio("Modo", ["Completo", "Paso a paso"], horizontal=True)
reuse = st.checkbox(
    "Reusar el resultado si esta transcripción ya se estimó (Idempotency-Key)",
    value=True,
)

if st.button("Estimar", type="primary", disabled=len(transcript.strip()) < 100):
    try:
        if mode == "Completo":
            extra = {"Idempotency-Key": idempotency_key(transcript)} if reuse else {}
            with st.spinner("Reformulando, recuperando y generando (unos 30 s)..."):
                response = call(
                    "/estimate/from-transcript",
                    {"transcript": transcript},
                    settings.estimate_api_key,
                    **extra,
                )
            if response.headers.get("Idempotent-Replayed") == "true":
                st.success("Resultado guardado: no se volvió a llamar al LLM.")
            body = response.json()
            render_estimate(body["estimate"])
            render_trace(body["trace"])
        else:
            key = settings.estimate_api_key
            with st.status("1 · Reformulación", expanded=True) as status:
                brief = call(
                    "/estimate/stages/reformulate", {"transcript": transcript}, key
                ).json()
                st.json(brief["query"])
                st.code(brief["search_text"], language=None)
                status.update(
                    label=f"1 · Reformulación ({brief['strategy']})", state="complete"
                )
            with st.status("2 · Retrieval", expanded=True) as status:
                filters = (
                    {"sectors": [brief["query"]["sector"]]}
                    if brief["query"]["sector"]
                    else {}
                )
                retrieval = call(
                    "/retrieval/search",
                    {"query": brief["search_text"][:2000], "filters": filters},
                    settings.retrieval_api_key,
                ).json()
                st.dataframe(
                    [
                        {
                            "id": c["id"],
                            "distancia": round(c["distance"], 3),
                            "presupuesto": c["budget_id"],
                            "módulo": c["module"],
                            "horas": c["estimated_hours"],
                        }
                        for c in retrieval["chunks"]
                    ],
                    hide_index=True,
                )
                status.update(
                    label=f"2 · Retrieval ({len(retrieval['chunks'])} chunks)",
                    state="complete",
                )
            if retrieval["low_confidence"]:
                st.warning(
                    "Ningún chunk pasó el umbral (más cercano: "
                    f"{retrieval['nearest_distance']}). No se llama al generador."
                )
            else:
                with st.status("3 · Ensamblado del contexto", expanded=False) as status:
                    assembled = call(
                        "/estimate/stages/assemble",
                        {"chunks": retrieval["chunks"]},
                        key,
                    ).json()
                    st.code(assembled["context"], language="xml")
                    status.update(
                        label=f"3 · Contexto ({assembled['tokens']} tokens, "
                        f"{assembled['budgets']} presupuestos)",
                        state="complete",
                    )
                with st.status("4 · Generación y validación", expanded=False) as status:
                    generated = call(
                        "/estimate/stages/generate",
                        {"query": brief["query"], "chunks": retrieval["chunks"]},
                        key,
                    ).json()
                    status.update(label="4 · Generación y validación", state="complete")
                render_estimate(generated["estimate"])
    except httpx.ConnectError:
        st.error(
            f"No se pudo conectar con el servicio IA en {settings.estimator_api_url}."
        )
    except httpx.TimeoutException:
        st.error("El servicio IA tardó demasiado en responder.")
    except httpx.HTTPStatusError as error:
        st.error(error_message(error))
