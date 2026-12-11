"""Augmentation (Sesión 9): chunks recuperados → bloque de contexto para el LLM.

Antipatrón que evita: `"\\n\\n".join(chunk.content for chunk in chunks)`. Así
el modelo no sabe dónde termina una fuente y empieza otra, ni con qué id
citarla, y tiende a mezclar datos de proyectos distintos como si fueran uno.

Decisiones (artículo «Augmentation» del curso, adaptado):

1. **Delimitadores XML.** Cada chunk va en `<source id="…">`, con la metadata
   como atributos (no en prosa): es lo que permite citar «source 142». La
   distancia va como atributo: es una señal explícita de relevancia.
2. **Agrupado por presupuesto** (nuestro agregado). Los `<source>` del mismo
   presupuesto van dentro de un `<budget>` con sus totales (horas y
   componentes del proyecto entero). Resuelve el fallo 5 del diagnóstico (un
   componente suelto pierde la escala del proyecto) y hace explícito qué
   fuentes son del mismo proyecto, contra las «mezclas cruzadas».
3. **Orden.** Por defecto, el más relevante primero: los presupuestos por su
   mejor distancia y, dentro, sus chunks por distancia. Con K chico el efecto
   «lost in the middle» es modesto. `u_pattern` alterna principio y final
   (rank 1 al principio, rank 2 al final…) para cuando K crezca.
4. **Recorte por chunk entero.** Si no entra en `max_tokens`, se descartan
   chunks enteros desde el menos relevante. Un chunk partido a la mitad es
   peor que uno menos. Los tokens se cuentan sobre el chunk YA envuelto en su
   XML: los delimitadores también se pagan.
5. **Contenido neutralizado.** Un chunk no puede cerrar su `</source>` ni
   abrir etiquetas: el texto del corpus es dato, no estructura del prompt. Se
   escapan solo `<` y `>` (con eso alcanza); el `&` queda tal cual, porque
   «Checkout &amp; Cart» ensucia lo que lee el modelo y gasta tokens.

Basado en app/generation/rag/context_assembler.py del curso (session_09_live).
"""

from dataclasses import dataclass, field
from itertools import groupby
from typing import Literal

from app.generation.rag.chunking.base import count_tokens
from app.generation.rag.schemas import RetrievedChunk

ContextOrder = Literal["relevance", "u_pattern"]


@dataclass(frozen=True)
class AssembledContext:
    """El bloque listo para el prompt y qué fuentes quedaron adentro.

    `sources` son los chunks que el modelo efectivamente ve: contra ellos se
    validan las citas después de generar (citar algo recortado es inventar).
    """

    text: str
    sources: list[RetrievedChunk]
    dropped: list[RetrievedChunk] = field(default_factory=list)
    tokens: int = 0

    @property
    def source_ids(self) -> set[int]:
        return {chunk.id for chunk in self.sources}

    @property
    def budgets(self) -> int:
        return len({_budget_key(chunk) for chunk in self.sources})


def render_source(chunk: RetrievedChunk) -> str:
    """Un chunk como `<source>` autodescriptivo; el contenido va escapado."""
    attributes = {
        "id": chunk.id,
        "chunk_type": chunk.chunk_type,
        "module": chunk.module,
        "estimated_hours": chunk.estimated_hours,
        "distance": f"{chunk.distance:.3f}",
    }
    return f"<source {_attributes(attributes)}>\n{_neutralize(chunk.content.strip())}\n</source>"


def render_budget(chunks: list[RetrievedChunk]) -> str:
    """Los `<source>` de un mismo presupuesto, dentro de su `<budget>` con totales."""
    first = chunks[0]
    attributes = {
        "id": first.budget_id or f"document-{first.document_id}",
        "sector": first.sector,
        "year": first.year,
        "total_hours": first.budget_total_hours,
        "total_components": first.budget_components,
        "retrieved_components": len(chunks),
    }
    body = "\n".join(render_source(chunk) for chunk in chunks)
    return f"<budget {_attributes(attributes)}>\n{body}\n</budget>"


def reorder_u_pattern(items: list) -> list:
    """rank 1 al principio, rank 2 al final, rank 3 segundo… (contra lost in the middle)."""
    front, back = items[0::2], items[1::2]
    return front + back[::-1]


def assemble_context(
    chunks: list[RetrievedChunk],
    *,
    max_tokens: int,
    order: ContextOrder = "relevance",
) -> AssembledContext:
    """Arma el bloque de contexto dentro de `max_tokens`.

    `chunks` llegan del retriever (ordenados por distancia). Primero se decide
    qué chunks entran (los más relevantes, enteros, hasta el presupuesto de
    tokens) y después cómo se presentan (agrupados y ordenados).
    """
    ranked = sorted(chunks, key=lambda chunk: chunk.distance)
    kept, dropped = _fit_to_budget(ranked, max_tokens)

    groups = _group_by_budget(kept)
    if order == "u_pattern":
        groups = reorder_u_pattern(groups)
    text = "\n\n".join(render_budget(group) for group in groups)
    sources = [chunk for group in groups for chunk in group]
    return AssembledContext(
        text=text,
        sources=sources,
        dropped=dropped,
        tokens=count_tokens(text) if text else 0,
    )


def _fit_to_budget(
    ranked: list[RetrievedChunk], max_tokens: int
) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
    """Los chunks enteros que entran, del más relevante al menos.

    Cuenta cada `<source>` envuelto más el costo del `<budget>` la primera vez
    que aparece un presupuesto. En cuanto uno no entra, se corta: saltear a uno
    más chico rompería el orden de relevancia.
    """
    kept: list[RetrievedChunk] = []
    seen_budgets: set[str] = set()
    used = 0
    for position, chunk in enumerate(ranked):
        cost = count_tokens(render_source(chunk))
        if _budget_key(chunk) not in seen_budgets:
            cost += count_tokens(render_budget([chunk])) - count_tokens(
                render_source(chunk)
            )
        if used + cost > max_tokens:
            return kept, ranked[position:]
        kept.append(chunk)
        seen_budgets.add(_budget_key(chunk))
        used += cost
    return kept, []


def _group_by_budget(chunks: list[RetrievedChunk]) -> list[list[RetrievedChunk]]:
    """Agrupa por presupuesto; los grupos, por su mejor distancia."""
    best: dict[str, float] = {}
    for chunk in chunks:
        key = _budget_key(chunk)
        best[key] = min(best.get(key, chunk.distance), chunk.distance)
    ordered = sorted(
        chunks,
        key=lambda chunk: (
            best[_budget_key(chunk)],
            _budget_key(chunk),
            chunk.distance,
        ),
    )
    return [list(group) for _, group in groupby(ordered, key=_budget_key)]


def _budget_key(chunk: RetrievedChunk) -> str:
    return chunk.budget_id or f"document-{chunk.document_id}"


def _neutralize(text: str) -> str:
    """Sin `<` ni `>` literales, el texto no puede abrir ni cerrar etiquetas."""
    return text.replace("<", "&lt;").replace(">", "&gt;")


def _attributes(values: dict) -> str:
    """Atributos `nombre="valor"`; los None no se escriben.

    El valor no puede cerrar su comilla (`"` → `'`) ni abrir etiquetas.
    """
    return " ".join(
        f'{name}="{_neutralize(str(value)).replace(chr(34), chr(39))}"'
        for name, value in values.items()
        if value is not None
    )
