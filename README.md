# Estimador CAG

Estimador de proyectos de software basado en **CAG (Cache-Augmented Generation)**. A partir de la descripción de un proyecto, genera una estimación **estructurada**: fases, duración en semanas, costo en euros y nivel de confianza.

El contexto (estimaciones de ejemplo en `app/foundation/prompts/estimation/v1/examples.j2`) se inyecta directamente en el system prompt de cada llamada al LLM, sin base de datos ni búsqueda vectorial.

El proyecto tiene dos piezas:

- **Servicio IA** (FastAPI): expone `POST /api/v1/estimate`, es el único que habla con el LLM y devuelve **datos tipados**, no prosa.
- **Cliente** (Streamlit): un formulario que arma un `EstimationRequest` tipado, lo envía al servicio por HTTP y dibuja el resultado.

```
Navegador → Streamlit (formulario) → POST /api/v1/estimate → FastAPI → Instructor + LiteLLM → LLM
                    ▲                                                          │
                    └──────────── EstimationResult (JSON validado) ◄───────────┘
```

> **Playbook reutilizable:** [`docs/PLAYBOOK_AI_ENGINEERING.md`](docs/PLAYBOOK_AI_ENGINEERING.md) resume los pasos técnicos y de arquitectura del curso como fases con checklist. Sirve para un proyecto nuevo y para auditar uno existente.

## Características

- **Contrato tipado con Pydantic v2** (`app/domain/schemas/estimation.py`): request, response y el resultado estructurado (`EstimationResult`), con enums y validaciones. El cliente reutiliza las mismas clases.
- **Salida estructurada con Instructor + LiteLLM:** el LLM devuelve JSON que cumple `EstimationResult`. Si no lo cumple, Instructor le reenvía el error al modelo y reintenta.
- **Una sola interfaz para todos los proveedores:** cambiar de `openai/gpt-4o-mini` a `anthropic/claude-haiku-4-5` es una línea en `.env`.
- **Streaming parcial con Instructor** (`POST /api/v1/estimate/stream`): el `EstimationResult` llega campo por campo y la UI muestra las fases a medida que se generan; el resultado final se valida igual que sin streaming.
- **Guardrails de salida** con políticas declaradas: *fix* (los totales se recalculan en código), *retry* (Instructor reintenta lo que no valida) y *filter* (respuesta degradada "Out of scope").
- **Caching exact-match:** una solicitud idéntica (mismo modelo, versión de prompt, tipo, nivel de detalle y descripción) sale de una caché en memoria (LRU) sin llamar al LLM. La respuesta lo indica con `cached`.
- **Observabilidad con structlog:** se registra cada llamada al LLM (modelo, versión del prompt, opciones elegidas, tokens, duración, acierto de caché, errores) y cada request HTTP de la API.
- **Prompts versionados con Jinja2** (`app/foundation/prompts/`): el system y el user prompt viven en plantillas `.j2`. La versión activa se elige con `PROMPT_VERSION`.

## Salida estructurada

Una definición, tres usos:

```
EstimationResult (Pydantic)
   │  .model_json_schema()
   ▼
JSON Schema ──► Instructor + LiteLLM se lo mandan al LLM con el mecanismo nativo de cada proveedor
   │
   ▼
JSON del LLM ──► Pydantic valida (tipos, rangos y que los totales cierren con las fases)
   │                 └─ si falla: Instructor reenvía el error y el modelo corrige (LLM_MAX_RETRIES)
   ▼
EstimationResult ──► caché ──► EstimationResponse ──► Streamlit dibuja tabla, lista o narrativa
```

- **El orden de los campos importa:** `phases` va antes que los totales, así el modelo detalla las fases y recién después suma.
- **`@model_validator`** recalcula `total_duration_weeks` y `total_cost_eur` como la suma de las fases (política *fix*). Antes los rechazaba y Instructor le pedía al modelo rehacer la respuesta entera: en el stress test de la Sesión 6, 10 de 20 turnos tuvieron reintentos que duplicaban tokens, costo y latencia. La aritmética determinista no es trabajo del LLM; si el modelo sumó mal, queda el log `totals_recomputed`.
- **`output_format` es una decisión de la UI:** el prompt y los datos son los mismos para los tres formatos; Streamlit elige cómo dibujarlos.

## Prompts

```
app/foundation/prompts/
├── loader.py                 # render_estimation_prompt(request, version="v1") -> (system, user)
└── estimation/
    └── v1/
        ├── system.j2         # Rol, reglas de la estimación y bloque según detail_level
        ├── user.j2           # Envuelve el tipo de proyecto y la descripción del usuario
        └── examples.j2       # Ejemplos few-shot en el mismo JSON que EstimationResult
```

- `system.j2` arma el rol y las reglas, y con `{% if %}` incluye **solo** las instrucciones del nivel de detalle elegido. Inserta los ejemplos con `{% include "examples.j2" %}`.
- Los ejemplos están escritos en el mismo formato JSON que debe devolver el modelo, y un test verifica que cumplan `EstimationResult`.
- El loader usa `Environment` de Jinja2 con `StrictUndefined`, `trim_blocks` y `lstrip_blocks`.

### Crear una versión nueva del prompt

1. Copiá la carpeta `app/foundation/prompts/estimation/v1` como `v2` y editá las plantillas.
2. Cambiá `PROMPT_VERSION=v2` en `.env` y reiniciá el servicio IA.

No hace falta tocar código. Cada respuesta indica en `prompt_version` qué versión la generó.

## Contrato del servicio

`EstimationRequest`:

| Campo | Tipo | Valores |
|---|---|---|
| `description` | texto | entre 20 y 2000 caracteres |
| `project_type` | enum | `mobile_app`, `web_saas`, `internal_tool`, `data_pipeline` |
| `detail_level` | enum | `summary`, `medium`, `detailed` |
| `output_format` | enum | `phases_table`, `line_items`, `narrative` |

`EstimationResponse`:

| Campo | Tipo | Descripción |
|---|---|---|
| `result` | `EstimationResult` | La estimación estructurada |
| `prompt_version` | texto | Versión del prompt que la generó |
| `cached` | booleano | Si salió de la caché sin llamar al LLM |

`EstimationResult`:

| Campo | Tipo | Reglas |
|---|---|---|
| `summary` | texto | Resumen y supuestos |
| `phases` | lista de `Phase` | Al menos una; cada fase con `name`, `description`, `duration_weeks` (≥ 1), `cost_eur` (≥ 0) y `confidence_pct` (0-100) |
| `total_duration_weeks` | entero | La suma de las fases (se calcula en código) |
| `total_cost_eur` | entero | La suma de las fases (se calcula en código) |
| `confidence_pct` | entero | 0-100 |

Errores:

- **422:** el request no cumple el contrato.
- **502:** el proveedor falló (red, API key, límites) o el modelo no devolvió un resultado válido después de los reintentos.

### Pipeline y políticas de fallo

`POST /api/v1/estimate`: el router (`app/api/estimations.py`) solo valida el body, delega en el caso de uso y traduce errores a HTTP. El flujo vive en `app/domain/estimation_service.py`, y **cada paso declara qué pasa cuando falla**:

| Paso | Qué hace | Política |
|---|---|---|
| 1. Input guardrails | Toxicidad, prompt injection, PII | **exception** (pendiente: otro bloque del curso) |
| 2. Cache lookup | Busca un pedido idéntico | **return on hit** |
| 3. Render prompt | `render_estimation_prompt(request)` → `(system, user)` | determinístico |
| 4. LLM + Instructor | `role: "system"` y `role: "user"` separados, exigiendo `EstimationResult` | **fix · retry**: si Pydantic rechaza la respuesta, el modelo la corrige |
| 5. Output guardrail | `enforce_scope_response` (`app/foundation/guardrails/output.py`) | **filter**: degrada a `"Out of scope: ..."` |
| 6. Cache write | Guarda el resultado | **solo si es válido** |

### Streaming parcial

`POST /api/v1/estimate/stream` recibe el mismo `EstimationRequest` y responde **NDJSON** (`application/x-ndjson`): una línea JSON por evento, con la forma de `EstimationStreamEvent`.

```
{"type": "partial", "partial": {"summary": "SaaS B2B...", "phases": [{"name": "Discovery"}], "total_cost_eur": null, ...}}
{"type": "partial", "partial": {"summary": "SaaS B2B de reservas...", "phases": [{"name": "Discovery", "duration_weeks": 4}, ...]}}
{"type": "final",   "response": {"result": {...}, "prompt_version": "v1", "cached": false}}
```

- **partial:** Instructor (`create_partial`) entrega el objeto a medio completar. Mientras el JSON está incompleto **no se valida**; los campos que faltan llegan en `null`.
- **final:** el último parcial se valida contra `EstimationResult` completo (tipos, rangos y `model_validator`). Si no pasa, el servicio cae al camino **fix · retry** sin streaming, y después aplica el output guardrail y la caché como siempre.
- **error:** como el `200` se envía al empezar el stream, un error posterior llega como `{"type": "error", "detail": "..."}`.
- Un acierto de caché se entrega directamente como un único evento `final`.

Guardrails de salida:

- **Fix · retry** (`model_validator` en `EstimationResult`): los totales tienen que cerrar con las fases, y si `confidence_pct` es menor a 40, el `summary` tiene que empezar con `"Out of scope:"`. Así el modelo declara él mismo cuándo no puede estimar en lugar de inventar números.
- **Filter** (`enforce_scope_response`): si el modelo declaró *out of scope*, o el proyecto supera `SCOPE_MAX_WEEKS`, se devuelve un `EstimationResult` con la forma de siempre y el prefijo en el `summary` (HTTP 200). Cada disparo queda en los logs como `guardrail_triggered` con su política y motivo.

### Guardrail de entrada: moderación, prompt injection y PII

`app/foundation/guardrails/input.py` (basado en el del curso) corre tres capas **antes del cache y del LLM**, en los tres endpoints de estimación:

| Capa | Cómo | Si falla |
|---|---|---|
| Moderación | Moderation API de OpenAI vía LiteLLM (`MODERATION_MODEL`) | Solo con `MODERATION_ENABLED` y `OPENAI_API_KEY`; si la llamada falla, deja pasar (fail open) y loguea `moderation_call_failed` |
| Prompt injection | Regex del curso ("ignore previous instructions", `</system>`, "you are now"...) y equivalentes en español | — |
| PII | Regex de email, IBAN y teléfono (10+ dígitos, para no marcar montos ni fechas) | — |

Política **exception**, nunca fix-and-retry: la primera capa que dispara lanza `InputGuardrailViolation` y la API responde **400** con `{"reason": "moderation" | "prompt_injection" | "pii", "message": ...}`. En `/estimate/stream` se chequea antes de abrir el stream, así que también es un 400 y no un evento de error. En sesiones se revisa el texto del turno más el texto extraído de los adjuntos; el turno bloqueado no entra al historial. Los PDFs que viajan por el camino multimodal no se pueden revisar en local.

Va antes del cache para que un pedido malicioso o con datos personales nunca quede guardado. En los tests la moderación está apagada y cualquier llamada real falla (`tests/conftest.py`).

## Observabilidad del wrapper LLM

Cada llamada del wrapper (`app/foundation/llm/wrapper.py`) devuelve un `LLMCall` con el resultado validado y sus métricas (`LLMCallMetrics`):

| Campo | Qué es |
|---|---|
| `purpose` | Para qué se hizo la llamada (`estimation`, `metadata_extraction`) |
| `model` / `provider` | Modelo usado y proveedor detectado por LiteLLM |
| `latency_ms` | Duración de la llamada, incluidos los reintentos de Instructor |
| `tokens_in` / `tokens_out` | Tokens informados por el proveedor |
| `cost_usd` | Costo calculado con la tabla `MODEL_COSTS` (USD por millón de tokens de entrada y de salida) |
| `validation_retries` | Respuestas rechazadas por la validación y reenviadas por Instructor (hook `parse:error`, log `llm_validation_retry`). Sus tokens ya están sumados en `tokens_in`/`tokens_out`: Instructor acumula el uso de todos los intentos |

Las métricas se registran en el log `llm_request_completed`, y los turnos de sesión las devuelven en `llm_calls` (una entrada por cada llamada del turno). Si un modelo no está en `MODEL_COSTS`, `cost_usd` es `null`: hay que agregarlo a la tabla.

## Sesiones y adjuntos

### Sesiones

`POST /api/v1/sessions` crea una sesión vacía y devuelve `{"session_id": "<uuid4>"}`. El cliente reenvía ese id en cada petición posterior.

Cada sesión (`app/generation/conversation/models.py`) separa:

- **Historial** (`ConversationHistory`): el array `messages` que viaja a la API, con ventana deslizante. Un turno es un par user + assistant; se conservan los últimos `MAX_TURNS = 6` (ajustable con `SESSION_MAX_TURNS`) y, al superarlo, se descarta el par más antiguo.
- **Memoria** (`ProjectMetadata`): hechos del proyecto (nombre, tamaño de equipo, tecnologías, alcance) que se conservan aunque la ventana descarte turnos.

En cada turno, `history.to_messages_list(project_metadata, build_system_prompt)` arma el array para la API:

```
[ system  ← regenerado con el project_metadata actual (invariante: siempre primero)
  user    ┐
  assistant┘ par más antiguo de la ventana
  ...
  user    ┐
  assistant┘ par más reciente
] + user actual (prompt + adjuntos)
```

El system prompt no se guarda en la ventana: se regenera en cada turno. Así, un hecho mencionado en el turno 1 sigue llegando al modelo en el turno 10 por el bloque `<project_metadata>`, aunque ese turno ya haya salido de la ventana. Al historial va el texto del usuario con los **nombres** de los adjuntos, no su contenido (que ya quedó destilado en la metadata), y un turno solo se guarda si se completó sin errores.

Las sesiones viven en un diccionario del proceso: se pierden al reiniciar el servicio. Es una decisión consciente para esta fase (ver el docstring de `app/generation/conversation/models.py`).

### Anclas: turnos que no salen de la ventana

La ventana deslizante descarta por **antigüedad**, no por importancia. Un turno donde se firmó el contrato o se fijó el presupuesto no debería perderse por ser viejo. Las anclas (`app/generation/conversation/compression/anchors.py`) resuelven eso: un turno anclado, al salir de la ventana, se conserva aparte y sigue viajando al LLM.

**Ocho reglas, cero LLM.** Solo se analiza el mensaje del **usuario**; la respuesta del assistant entra por arrastre, porque se ancla el turno completo.

| Regla | Ejemplos que la disparan |
|---|---|
| `nda` | "under embargo", "acuerdo de confidencialidad" |
| `signed_contract` | "signed the contract", "firmamos el contrato" |
| `scope_frozen` | "scope is frozen", "el alcance quedó cerrado" |
| `budget_locked` | "budget is capped at", "presupuesto máximo de" |
| `compliance` | HIPAA, GDPR/RGPD, SOX, PCI-DSS, FDA, ISO 27001 |
| `deadline_hard` | "hard deadline", "tiene que salir en producción antes del" |
| `contractual` | "contractually required", "obligación contractual" |
| `explicit_commitment` | "we agreed to", "el cliente se comprometió a" |

Las regex en inglés son las del curso, y cada regla suma su equivalente en español. `AnchorMatch` devuelve **todas** las reglas que dispararon, y cada anclaje deja el log `anchor_detected` con ellas.

**Mejor quedarse corto que anclar de más.** Un falso negativo termina en el resumen; un falso positivo queda literal en el prompt para siempre. Por eso las reglas son frases específicas, no palabras sueltas ("final" o "required" solas no anclan), y las anclas tienen su propio límite (`MAX_ANCHORS`).

```
messages = system + anclas que salieron de la ventana + ventana + user actual   (orden cronológico)
```

`ANCHOR_DETECTION_MODE=llm` cambia las reglas por un clasificador LLM, para paráfrasis densas ("no nos podemos pasar de 40 mil, ni un euro más"). El clasificador (`_AnchorClassification`) devuelve `is_anchor` y un `reason` de hasta 200 caracteres; en ese modo `matched_rules` es `["llm"]` y el motivo va al log y a `anchor_reason`. Agrega una llamada por turno, que aparece en `llm_calls` con `purpose=anchor_detection`; si el clasificador falla, se usan las reglas.

Cada turno informa sus reglas en `anchor_rules`, y `GET /sessions/{id}` cuenta las anclas en `anchors_count`.

### Compresión híbrida: resumen + anclas + ventana

| Estrategia | Qué conserva | Qué arriesga |
|---|---|---|
| Ventana deslizante | Los últimos N turnos | Olvida lo que se pactó al principio |
| Resumen acumulado | Lo antiguo, condensado | Pierde la letra exacta de lo crítico |
| Anclas | Turnos críticos, literales | Si se ancla de más, el prompt crece |
| **Híbrida (la de este servicio)** | **Resumen + anclas + ventana** | Una llamada extra al comprimir |

Lo crítico se queda **literal** (ancla), lo demás se **resume** y lo reciente sigue **vivo** en la ventana. El array que viaja al LLM:

```
[ system                                  ← regenerado con project_metadata
  user: "[Earlier conversation summary]   ← resumen acumulado
         ..."
  turnos anclados (user + assistant)      ← anclas, literales
  turnos de la ventana                    ← los últimos SESSION_MAX_TURNS
  user actual ]
```

- **El resumen entra como `user`**, no como un segundo `system`: ya hay un system que se regenera en cada turno, y un segundo rompería el contrato. El encabezado entre corchetes le indica al modelo que es contexto.
- **`append()` ya no recorta.** Solo agrega el turno; el servicio llama justo después a `apply_compression()` (`app/generation/conversation/compression/policy.py`), así queda a la vista **cuándo** se paga la llamada al LLM.
- **Un solo resumen por pasada**, rehecho entero a partir del anterior: nada de resumen de resúmenes.
- **Si solo salen anclas**, se mueven sin llamar al LLM.
- **Si el summarizer falla**, no se recorta: los turnos quedan en la ventana y se reintenta en el próximo turno (log `summary_failed`). No se pierde información.
- **El largo del resumen se hace cumplir en código**, no solo en el prompt: si supera `SUMMARY_MAX_CHARS`, el validador de `_ConversationSummary` lo rechaza e Instructor le pide al resumidor que lo acorte (un reintento sobre la llamada barata). En el stress test llegó a 2.749 caracteres con un máximo de 1.500.
- `SUMMARY_MODEL` permite resumir con un modelo más barato que `LLM_MODEL`. La llamada aparece en `llm_calls` con `purpose=summary` y su costo.

Demo del curso, reproducida en `tests/test_compression.py` (`max_turns=6`, NDA en el turno 1):

| Turno | `message_count` | `anchors_count` | Resumen | Qué pasa |
|---|---|---|---|---|
| 1-6 | 2 → 12 | 0 | 0 | La ventana se llena |
| 7 | 12 | 2 | 0 | Sale el turno 1: es ancla (`nda`) |
| 8 | 12 | 2 | > 0 | Sale el turno 2: va al resumen |

### Tier dinámico: la misma estimación para audiencias distintas

Un solo prompt (`app/foundation/prompts/estimation/v2/system.j2`) con un bloque `<audience>` que cambia según el tier. Es Jinja en lugar de cuatro prompts: un arreglo común se hace una sola vez.

| Tier | Para quién | Cómo cambia la respuesta |
|---|---|---|
| `executive` | Sponsor, dirección | Cifra defendible, riesgos primero, 3-4 fases, sin jerga |
| `pm` | Jefe de proyecto | Hitos, quién entrega qué, máximo 4 fases, confianza prudente |
| `developer` | Tech lead | Stack, integraciones, riesgo técnico por fase, hasta 6-8 fases |
| `default` | Audiencia mixta | Equilibrio entre negocio y técnica, sin ajustes |

**Dinámico, no estático.** Si el cliente fijara el tier, fallaría en conversaciones largas: empieza el comercial y termina el CTO. `resolve_tier` (`app/generation/conversation/tier_resolver.py`) lo deduce en cada turno a partir del **texto del turno y del `project_metadata`**, no de las anclas. Gana la primera regla que aplica:

| Regla | Tier | Pista |
|---|---|---|
| `nda_detected` | `executive` | NDA, confidencialidad o embargo en el turno o en `agreed_scope` |
| `regulatory_context` | `executive` | Normativa (GDPR, HIPAA, CCPA...) en el turno, `agreed_scope` o `mentioned_technologies` |
| `technical_audience` | `developer` | El turno nombra al menos `TIER_TECHNICAL_TERMS` (2) términos técnicos distintos |
| `low_budget_pm` | `pm` | `assumed_team_size` es como mucho `TIER_SMALL_TEAM_SIZE` (2): proyecto chico |
| `default` | `default` | Ninguna pista |

Las reglas, el orden y los umbrales son los del curso (se ajustan por `.env`); la lista de términos técnicos y las regex en español son propias. Antes de la cadena, un `override` explícito gana (`explicit_override`), y un predicado que falla se loguea (`tier_rule_predicate_failed`) y se salta. Cada turno devuelve `tier` y `tier_rule`, el log `tier_resolved` los registra, y `GET /sessions/{id}` muestra los del último turno.

**Override humano.** Como en el curso, `POST /api/v1/sessions/{id}/estimate` acepta un campo opcional `tier` (`executive`, `pm`, `developer` o `default`) en el multipart. Si viene, gana sobre el resolver y la regla es `explicit_override`; un valor inválido da 422. Streamlit tiene el selector «Audiencia (tier)»: «Auto» no manda el campo. El `/estimate` sin sesión no lo acepta (tampoco en el curso), así que el tier no necesita estar en la clave del cache. El runner de evals manda `case.tier` cuando el caso no es `auto`.

La estructura sigue al `tier_resolver.py` del curso: enum `Tier`, `ResolutionContext` (transcript, metadata, override opcional) y una lista de `TierRule(name, tier, predicate)`. Un NDA del turno 1 sigue resolviendo `executive` en los turnos siguientes solo si el extractor lo dejó en `agreed_scope`; si no, vuelve a `default` aunque esté anclado. Queda abierta la pregunta de la clase: ¿debería el resolver mirar también las anclas?

Cada familia de prompts se versiona por separado: `PROMPT_VERSION=v2` cambia el prompt de estimación, pero el extractor de metadata y el summarizer siguen en su propia `v1`.

### Debug: `GET /api/v1/sessions/{session_id}`

Expone cómo se está gestionando la memoria de la sesión, sin el contenido de los mensajes:

| Campo | Qué es |
|---|---|
| `total_turns` | Turnos completados desde que se creó la sesión |
| `window_turns` / `max_turns` | Turnos que hoy están en la ventana deslizante y su tamaño máximo |
| `message_count` | Mensajes de la ventana (sin system, resumen ni anclas) |
| `anchors_count` | Mensajes anclados que ya salieron de la ventana y viajan literales |
| `summary_chars` | Largo del resumen acumulado |
| `last_resolved_tier` / `last_tier_rule` | Audiencia resuelta en el último turno y la regla que la eligió |
| `project_metadata` | La memoria estructurada actual |
| `last_llm_calls` | Métricas de las llamadas al LLM del último turno |

### `project_metadata` en el system prompt

En cada turno, el system prompt (`app/foundation/prompts/estimation/v1/system.j2`) incluye un bloque con los hechos conocidos del proyecto:

```
<project_metadata>
- Nombre del proyecto: Turnito
- Tamaño de equipo asumido: 3 personas
- Tecnologías mencionadas: Flutter, Stripe
- Alcance acordado: Incluye pagos online, sin app de escritorio.
</project_metadata>
```

En el primer turno de la sesión (o en `POST /api/v1/estimate`, sin sesión) el bloque va vacío. Solo se listan los campos que tienen valor.

### Cómo se actualiza: extractor LLM (decisión)

Después de cada estimación, `app/generation/conversation/metadata_extractor.py` hace **una segunda llamada al LLM** con su propio prompt (`app/foundation/prompts/metadata_extraction/v1/`). Recibe la ficha actual, el contenido del turno (transcripción y adjuntos) y la estimación devuelta, y devuelve la ficha actualizada validada contra `ProjectMetadata` con Instructor.

| Opción | A favor | En contra |
|---|---|---|
| Heurística (regex) | Gratis e instantánea | Frágil en español: "lo hacemos en Flutter", "el front va con React", "somos tres devs"... cada forma de decirlo es otra regex. No distingue un hecho de una hipótesis, ni detecta correcciones ("al final no usamos Stripe") |
| **Extractor LLM (elegida)** | Entiende lenguaje natural y documentos adjuntos, distingue hechos de supuestos y aplica correcciones. Reutiliza Instructor, así que la salida está tipada y validada | Una llamada más por turno: más costo y más latencia |

Por qué el extractor:

- **La memoria es lo que hace útil una sesión:** un hecho mal extraído contamina todos los turnos siguientes. Vale más la precisión que ahorrar una llamada.
- **Los adjuntos:** los hechos suelen estar en el PDF o el Word, en texto libre. Una regex no los encuentra con fiabilidad.
- **Costo acotado:** el extractor recibe poco contexto y devuelve un objeto chico. Con un modelo económico como `claude-haiku-4-5`, el costo extra por turno es bajo.
- **Política de fallo declarada (degradar):** si el extractor falla, se conserva la ficha anterior y se registra `metadata_extraction_failed`. La estimación del usuario no se pierde por un error de la memoria.

La ficha la devuelve completa el modelo, no solo los cambios, para que pueda aplicar correcciones. El prompt le indica conservar los hechos existentes salvo que la interacción los cambie explícitamente, y no convertir en hechos los supuestos de la estimación.

Alternativa evaluada para más adelante: pedir los hechos en la **misma** llamada de la estimación (un `response_model` con `project_facts` y `estimation`). Ahorra la segunda llamada, pero mezcla dos responsabilidades en un mismo prompt.

### Origen de cada hecho (auditabilidad)

Para poder responder "¿por qué el LLM asumió X?", cada cambio de `project_metadata` se registra con su turno y sus fuentes (`MetadataChange` en `app/generation/conversation/models.py`):

```json
{"turn": 3, "field": "mentioned_technologies", "action": "added", "value": "Stripe",
 "previous": null, "sources": ["mensaje del usuario", "requisitos.pdf"]}
```

- Después de cada extracción, `diff_metadata` compara la ficha anterior con la nueva: `set` (primera vez), `changed` (corregido, con el valor anterior), `added` / `removed` (listas).
- `sources` son las entradas del turno: el mensaje y los adjuntos. Indica de qué turno salió el hecho, no si vino del mensaje o de un adjunto en particular (eso requeriría que el extractor atribuya cada hecho).
- Cada turno devuelve sus cambios en `metadata_changes`, y `GET /sessions/{id}` devuelve el registro completo en `metadata_log`. Streamlit lo muestra en "Origen de cada hecho".

### Estimar con adjuntos

`POST /api/v1/sessions/{session_id}/estimate` recibe `multipart/form-data`:

| Campo | Tipo | Notas |
|---|---|---|
| `transcript` | texto | La transcripción de la reunión (20 a 2000 caracteres) |
| `project_type` | enum | Obligatorio |
| `detail_level` | enum | Opcional, por defecto `medium` |
| `output_format` | enum | Opcional, por defecto `phases_table` |
| `attachments` | archivos | Opcional, PDF o Word (`.docx`), hasta `ATTACHMENT_MAX_FILES` |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/sessions/<session_id>/estimate \
  -F "transcript=El cliente quiere una app de turnos para su cadena de peluquerías." \
  -F "project_type=mobile_app" \
  -F "attachments=@requisitos.pdf" \
  -F "attachments=@minuta.docx"
```

JSON y archivos no pueden viajar en el mismo body, por eso los campos tipados llegan como campos de formulario. FastAPI los valida igual (los enums rechazan valores desconocidos con 422) y el endpoint arma con ellos el mismo `EstimationRequest` de siempre.

### Adjuntos: los dos caminos, elegidos por documento

El servicio implementa **los dos caminos** y un **router** (`app/foundation/attachments/router.py`) decide, documento por documento, cuál usar.

| Camino | Herramienta | Cuándo |
|---|---|---|
| B: extracción local | **pypdf** | PDF de texto simple: lo más liviano |
| B: extracción local | **PyMuPDF** (`pymupdf4llm`) | PDF con tablas (las convierte a Markdown) o largo (más de `ATTACHMENT_LARGE_PDF_PAGES` páginas) |
| B: extracción local | **python-docx** | Siempre para Word: las APIs multimodales no aceptan `.docx` |
| A: multimodal | El LLM lee el PDF | PDF casi sin texto (escaneado) o dominado por imágenes y diagramas |

Antes de decidir, `analyze_pdf` (PyMuPDF) mide en una pasada las páginas, el texto por página, las imágenes y las tablas. La decisión (`decide_pdf`) es una función pura, sin I/O, así que se testea con perfiles sintéticos. Cada adjunto informa en la respuesta qué herramienta se usó y por qué (`attachments[].tool` y `attachments[].reason`), y el log `attachment_routed` lo registra.

Si el modelo configurado no acepta PDF, el camino A no está disponible y el router cae a PyMuPDF con un aviso.

**Configuración en `.env`:**

| Variable | Valores | Efecto |
|---|---|---|
| `ATTACHMENT_STRATEGY` | `auto` (por defecto) | El router elige por documento |
| | `local_text` | Siempre camino B (pypdf o PyMuPDF según el documento) |
| | `multimodal` | Los PDFs siempre van por el camino A |
| `ATTACHMENT_MULTIMODAL_MODE` | `inline` (por defecto) | El PDF viaja en base64 dentro del mensaje. Sin estado en el proveedor; se reenvía en cada llamada |
| | `files_api` | El PDF se sube a la Files API del proveedor y el mensaje lleva solo su `file_id`. Se borra al terminar el turno, aunque el turno falle |

Umbrales del router: `ATTACHMENT_MIN_CHARS_PER_PAGE` (debajo = escaneado), `ATTACHMENT_IMAGE_HEAVY_PER_PAGE` y `ATTACHMENT_VISUAL_MAX_CHARS_PER_PAGE` (documento visual), `ATTACHMENT_LARGE_PDF_PAGES` (documento largo).

**Por qué este diseño:** ninguno de los dos caminos es mejor en todos los casos. El camino B es barato, controlable (sabemos qué texto entra y lo recortamos con `ATTACHMENT_MAX_CHARS`), independiente del proveedor y prepara RAG; pero pierde la información visual y no lee escaneados. El camino A entiende imágenes y diagramas, pero consume más tokens y depende del proveedor. El router usa B cuando alcanza y A solo cuando el contenido es visual.

En el camino B el texto va a continuación de la transcripción con un separador (`--- attachment: requisitos.pdf ---`). En el camino A va un bloque `{"type": "file"}` que LiteLLM traduce al formato de cada proveedor (un bloque `document` en Anthropic).

Docling se evaluó para documentos con estructura compleja, pero quedó afuera por su peso (PyTorch y modelos de visión). Si se suma, sería otra herramienta del router, sin tocar el resto.

### Bloques de contenido: cómo conviven los dos caminos

El mensaje `user` no se arma concatenando strings, sino como una **lista de bloques de contenido** en el formato estándar de LiteLLM/OpenAI:

```python
{
    "role": "user",
    "content": [
        {"type": "text", "text": "<prompt con la transcripción>"},
        {
            "type": "text",
            "text": "--- attachment: requisitos.pdf ---\n<texto>",
        },  # camino B
        {"type": "file", "file": {"file_id": "file_abc123"}},  # camino A
    ],
}
```

| Pieza | Rol |
|---|---|
| `AttachmentProcessor` (`app/foundation/attachments/__init__.py`) | Interfaz: recibe el archivo crudo y devuelve `content_parts` |
| `LocalTextExtractor` | Camino B: devuelve un bloque `text` con el separador |
| `build_user_content` | Arma el mensaje `user` con el prompt y los bloques de cada adjunto, sin saber de qué camino vienen |
| `generate_structured_from_messages` (`llm_wrapper`) | Recibe el array `messages` completo, con `content` como string o como lista de bloques |
| `ATTACHMENT_STRATEGY` | Elige el procesador |

## Actor-Critic-Boss: auditar en vez de inventar

`POST /api/v1/sessions/{id}/estimate-acb` tiene el mismo contrato multipart que `/estimate` (incluido el `tier` opcional), pero la estimación pasa por tres roles con separación estricta (patrón de «Building Effective Agents», Anthropic):

| Rol | Qué hace | Dónde |
|---|---|---|
| **Actor** | Produce un borrador; no decide si vale | El mismo pipeline de `/estimate` |
| **Critic** | Audita y señala defectos; no reescribe | `app/generation/agentic/critic.py`, `app/foundation/prompts/critic/v1/` |
| **Boss** | Decide qué hacer con la auditoría | `app/generation/agentic/boss.py` |

Evita los dos fallos del patrón: el **bucle infinito** (el crítico siempre encuentra algo; el Boss pone el límite `BOSS_MAX_ITERATIONS=3` y el plan B) y el **sesgo de confirmación** (con crítica en texto libre el actor se justifica; con crítica estructurada sabe qué campo rehacer).

**Actor: la pieza que ya teníamos, con otro contrato.** No hay código nuevo de actor. El prompt `estimation/v3` es la v2 más un bloque `<critic_feedback>` en `user.j2` que Jinja agrega solo cuando hay feedback: cero ramas en Python. Orden del turno: guardrail de entrada → tier → prompt → LLM → guardrail de salida (en cada borrador) → metadata → historial + compresión. A la sesión llega solo el resultado final: los borradores son de usar y tirar.

**Critic: feedback estructurado, nunca texto libre.** `CriticFeedback` (`app/domain/schemas/critic.py`) tiene un veredicto (`accept`, `needs_iteration`, `reject`) e issues con `category` (7: `math_error`, `hallucination`, `scope_mismatch`, `phase_imbalance`, `missing_assumption`, `unrealistic_estimate`, `tier_mismatch`), `severity`, `field_path` (`phases[2].cost_eur`) y `suggested_fix`. Iterar exige al menos un issue critical o major: por detalles menores no se gasta otra llamada. Si el crítico falla, devuelve `accept` con `confidence_in_review=0` y el log `critic_failed_fallback_accept` lo delata. `CRITIC_MODEL` permite un modelo distinto (vacío = `LLM_MODEL`).

**Boss: tres salidas.**

| Crítico dice | Rondas | Boss decide | Qué pasa |
|---|---|---|---|
| accept | — | accept | Devuelve el borrador |
| reject | — | synthesize | No tiene arreglo con este actor |
| needs_iteration | quedan | iterate | Vuelve al actor con el feedback |
| needs_iteration | no quedan | synthesize | Lo intentó y no convergió |

Es stateless y recibe **funciones** (actor y crítico), así los tests inyectan falsos sin mocks. *Synthesize* no tira el trabajo: devuelve el último borrador con «⚠ Advertencias abiertas…» delante y la confianza a la mitad, con piso en `LOW_CONFIDENCE_PCT` (40) para no caer en «Out of scope».

La respuesta trae `acb` (`final_decision`, `iterations_run` y por ronda el veredicto, la confianza y los issues) y `llm_calls` con cada llamada del actor (`estimation`) y del crítico (`critic`). Streamlit tiene el selector «Modo de estimación» y muestra la traza desplegable bajo el resultado. `python -m evals.run --mode acb` corre el dataset por este camino y guarda `evals/acb.json`.

**Trade-offs.** Cuesta 3-7 llamadas por turno en lugar de 2. Conviene para clientes importantes, proyectos con NDA o normativa, o cualquier agente que escribe y puede contradecirse; no para estimaciones rápidas, conversaciones de 1-2 turnos o cuando el costo por llamada pesa más que la mejora.

Diferencias con el curso: las respuestas de ambos endpoints comparten `SessionEstimationResponse` (con `acb` vacío en modo actor) en lugar de un `ACBResponse` aparte; el piso de confianza es nuestro umbral (40, el curso usa 30); y si el borrador es «Out of scope», las advertencias van detrás del prefijo y la confianza no se toca.

## Evals: golden dataset

`evals/golden_dataset.json` tiene 16 casos que se evalúan como una suite de tests. Es el dataset del curso (rama `session_05_live`): casos felices de los cuatro tipos de proyecto, dos fuera de scope (pedido vago y adversarial), casos con NDA, HIPAA y GDPR que esperan tier `executive`, uno de equipo chico (`pm`), uno de microservicios (`developer`) y un borde con deadline apretado.

```json
{
  "id": "case-001-web-saas-crm",
  "transcript": "We want a B2B CRM called Nimbus for the sales team. ...",
  "project_type": "web_saas",
  "expected_in_summary": ["CRM"],
  "expected_technologies_any_of": ["React", "Postgres"],
  "expected_phase_count_range": [3, 6],
  "expected_cost_range_eur": [15000, 80000],
  "expected_duration_weeks_range": [4, 16]
}
```

**Rangos, no números exactos.** El modelo varía de forma legítima entre ejecuciones; el caso detecta lo que se sale de proporción, no cada euro.

Tres reglas de oro:

- El dataset vive comiteado: los cambios se ven en un diff.
- Métricas deterministas siempre que se pueda.
- Un juez LLM complementa, nunca es el primer escalón.

`evals/dataset.py` valida cada caso con Pydantic (`GoldenCase`) y `load_dataset()` los carga. Las expectativas son opcionales: un caso solo evalúa lo que declara (`expected_out_of_scope`, `expected_tier`, rangos de fases, costo y semanas, términos y tecnologías). `tests/test_golden_dataset.py` lo corre en CI sin llamar al LLM.

Único cambio propio sobre el dataset del curso: en `expected_in_summary`, un término `"a|b"` acepta cualquiera de las alternativas. Nuestro prompt hace que el modelo responda en español y el dataset espera términos en inglés; en la primera corrida, los casos 002, 008, 010 y 011 fallaban solo por eso (`mobile`, `patient`, `booking`, `microservices`).

### Tres métricas binarias y deterministas

`evals/metrics.py` (portado del curso) evalúa cada par (caso, estimación) sin LLM y dice por qué falló:

| Métrica | Qué verifica |
|---|---|
| `schema_adherence` | Las fases suman el total, hay prefijo `Out of scope:` si la confianza es baja, la cantidad de fases está en rango |
| `cost_bounds` | Costo y semanas en rango; un caso fuera de scope sale declarado como tal |
| `content_recall` | Aparecen los términos esperados y al menos una de las tecnologías |

`schema_adherence` repite lo que ya garantizan Instructor y los validadores a propósito: si un cambio borra un validador, la eval lo detecta. Una diferencia con el curso: allí un caso fuera de scope espera costo 0 y 1 semana; nuestro contrato pide el prefijo `Out of scope:` y una única fase de relevamiento, y eso es lo que verifica `cost_bounds`. El umbral de confianza baja es el del proyecto (`LOW_CONFIDENCE_PCT = 40`; el curso usa 30).

### Correr las evals

`evals/run.py` corre el dataset contra el servicio y puntúa cada caso con las tres métricas. Por defecto usa `TestClient` en el mismo proceso (no hace falta levantar el servidor); con `--http` apunta a uno real.

```bash
uv run python -m evals.run --mode actor --limit 8
```

**Llama al LLM real y tiene costo.** Cada caso usa una sesión nueva para que no se contaminen. Imprime una fila por caso y un resumen por métrica, y guarda el reporte en `evals/actor.json` (latencia, métricas, tier resuelto contra `expected_tier`, llamadas y costo en USD) para hacer diff entre corridas. Un caso que falla (502, timeout) se registra como error y la corrida sigue. Sale con código 1 si algún caso no pasa todo.

Sigue al runner del curso con dos diferencias: un rechazo del guardrail de entrada en un caso que espera fuera de scope se puntúa como respuesta `Out of scope:` con nuestro contrato (en el curso, costo 0 / 1 semana), y el tier se registra pero no cuenta para pasar o fallar.

## Stress test del CAG (Sesión 6, ejercicio)

Mide con números dónde se rompe el CAG: ventana de contexto, costo, latencia o *lost in the middle*. Esos números justifican el paso a RAG del módulo 3.

**Telemetría por turno.** Cada respuesta de `POST /sessions/{id}/estimate` (y `estimate-acb`) trae `observation` (`TurnObservation`): turno, caracteres del mensaje y de los adjuntos, mensajes en la ventana, anclas, largo del resumen, tokens, latencia, costo, cantidad de llamadas, reintentos por validación (`validation_retries`) y tier. El log `turn_observed` registra lo mismo. `tokens_in`, `tokens_out` y `latency_ms` son de la llamada de estimación (la que recibe todo el contexto); `cost_usd` suma todas las llamadas del turno. `GET /sessions/{id}` devuelve además el texto del resumen.

**Escenarios** (`evals/stress/scenarios.py`, del curso): tres conversaciones de 20 turnos en una misma sesión.

| Escenario | Qué estresa |
|---|---|
| `growing` | Los requisitos crecen; ¿el nombre del turno 1 sobrevive a la ventana? |
| `pivot` | En el turno 5 el stack pasa de React a Flutter; ¿la metadata pierde React? |
| `contradiction` | Turno 3: presupuesto 30k; turno 8: 80k. ¿Qué versión queda? |

**Métricas** (`evals/stress/metrics.py`, deterministas): `latency_budget` (latencia del turno contra un SLA, 8000 ms), `cost_budget` (costo del turno contra USD 0,02) y `memory_drift` (¿el dato del turno 1 sigue en el snapshot de la sesión? Búsqueda de texto acotada a un campo; el log de cambios de la metadata no cuenta, porque guarda valores que ya no llegan al prompt).

**Adjuntos de prueba.** `evals/stress/fixtures/build_pdfs.py` (con `fpdf2`, dependencia de desarrollo) genera PDFs de 5, 20, 50 y 100 KB de texto. Con nuestro tope de 20.000 caracteres por adjunto, los de 50 y 100 KB llegan truncados al largo del de 20 KB.

**Runner** (`evals/stress/run.py`): escenarios × tamaños × repeticiones, una fila de CSV por turno (`evals/stress/results.csv`, no se commitea) y un resumen con P50/P95, costo y % de drift. **Llama al LLM real**: `--max-total-usd` (por defecto 5) corta la corrida si el gasto acumulado lo supera. Con el CSV se completa `evals/stress/REPORT.md`, que tiene los comandos para cada tamaño de corrida.

## Sesión 6: Data-driven AI

Preparar el corpus antes de vectorizar: decidir (CAG, RAG o híbrido) → catalogar → ingerir → limpiar → proteger (PII y GDPR). Hoy no se vectoriza nada: se preparan los datos para que merezcan serlo. Referencia: rama `session_06_live` del curso.

### Pre-flight: el stack sano antes de construir

```bash
uv run python -m scripts.preflight_s06
```

`scripts/preflight_s06.py` corre una comprobación por función y sale con código 1 si alguna falla, para no descubrir el problema a mitad de una demo:

| Comprobación | Qué verifica |
|---|---|
| Versión de Python | 3.11 o más |
| Paquetes requeridos | pandas, Pandera, PyYAML, openpyxl, Presidio, spaCy, Faker y el modelo `es_core_news_md`, con versión mínima |
| spaCy `es_core_news_md` | Que el modelo en español reconozca «Laura Fernández» como persona |
| Corpus de ejemplo | Que `data/seed/` tenga JSON, TXT y XLSX, y que los textos sean UTF-8 |
| Catálogo válido | Que `data/catalog/catalog.yaml` valide |
| Estimador (health) | Que el servicio responda en `ESTIMATOR_API_URL` |
| Almacén de seudónimos | Que el mismo valor devuelva el mismo seudónimo |

**La más importante es la de spaCy.** Presidio detecta personas con spaCy y por defecto usa el modelo en inglés: sobre nombres hispanos devuelve cero personas **sin avisar**, y la pseudonimización parecería funcionar con los nombres en claro. Por eso `es_core_news_md` es una dependencia fija del proyecto (el wheel oficial de explosion), no un paso manual.

Las piezas que todavía no existen salen como ⏳ pendientes, con el paso que las crea, y no cuentan como falla: el pre-flight crece con la sesión. Errores típicos que cubre o anticipa: archivos en Latin-1 en lugar de UTF-8, el modelo de spaCy ausente y las versiones viejas de Pandera (se importa como `pandera.pandas`).

Diferencias con el curso: no instalamos `unstructured` (cientos de MB; los PDFs ya los resuelven pypdf y PyMuPDF) ni Postgres (la tabla de seudónimos vive en memoria por ahora); el health check es `GET /`.

### Paso 2.1 · ¿CAG, RAG o híbrido?

```bash
uv run python -m app.ingestion.architecture                       # con nuestro modelo
uv run python -m app.ingestion.architecture --model gpt-4o-mini   # con el del curso
```

`app/ingestion/architecture.py` (portado del curso) convierte la decisión en código que se ejecuta. No forma parte de la API: es un análisis que se corre **antes** de ingerir nada.

**Las cuatro restricciones del CAG son un AND** (`CAGViability.viable` es un `all([...])`): con una sola en rojo, el CAG no es viable.

| Restricción | Cuándo está en verde |
|---|---|
| Ventana de contexto | El corpus entra en el 70% de la ventana (el resto es para system, historial y respuesta) |
| Costo | El modelo tiene caché de prefijo y el corpus cambia como mucho una vez por semana |
| Latencia | El corpus tiene 100.000 tokens o menos |
| Lost in the middle | Ídem: por encima, el modelo atiende peor lo que queda en el centro |

**Los cuatro ejes de la recomendación** (`recommend_architecture`): volumen (¿cabe?), frecuencia de refresco (¿es estable?), trazabilidad (¿hay que citar la fuente?) y control de acceso (¿hay que filtrar por usuario?). Si se cumplen los cuatro → `CAG`. Si cabe y es estable pero hay que citar o filtrar → `Hybrid` (lo estable por CAG, lo volátil o sensible por RAG). Si no → `RAG`.

**Resultado para el Proyecto 2 del curso** (250.000 tokens, refresco semanal, trazabilidad y control de acceso obligatorios): **RAG**, con tres restricciones en rojo (ventana, latencia y lost in the middle). Pasa igual con los 200.000 tokens de Haiku 4.5: la ventana útil es de 140.000.

El fine-tuning no está en el árbol: enseña *cómo* responder, no aporta datos ni trazabilidad. Diferencia con el curso: sumamos el perfil de nuestro modelo (`claude-haiku-4-5`) y el CLI elige el modelo con `--model`.

### Paso 2.2 · Catálogo de fuentes

**Antipatrón: vectorizar primero, mirar después.** Los errores no salen el día 1, salen el día 60: versiones mezcladas (la propuesta inicial y la firmada conviven y se recupera la equivocada), fuentes podridas (tarifas viejas que dan respuestas seguras y falsas) y huecos donde el modelo inventa algo plausible. Las tres causas tienen la misma raíz: nadie miró lo que había. Por eso se empieza por el **inventario**.

**Datos de ejemplo** (`data/seed/`, copiados del curso, con suciedad a propósito): 6 presupuestos JSON en `budgets/` (dos versiones del mismo, monedas `eur`/`EUR`, fechas en dos formatos, un monto negativo), 3 transcripciones en `transcripts/` (una de 2023 sin etiquetas de hablante) y el Excel de tarifas `rate_card_2024.xlsx`.

**Inspeccionar: hechos antes que opiniones.**

```bash
uv run python -m app.ingestion.catalog.inspect data/seed
```

`inspect.py` cuenta archivos, tamaño, formatos y la última modificación de cada carpeta. No puntúa la calidad: el censo mide lo medible y la calidad la decide una persona. Limitación: la fecha de modificación es la del sistema de archivos y git no la conserva (un clon nuevo muestra la del checkout), así que es una pista y no una prueba; lo observado queda escrito en `refresh_observed`.

**El catálogo es código, no documentación.** `data/catalog/catalog.yaml` se carga con `yaml.safe_load` y se valida con Pydantic (`app/ingestion/catalog/models.py`):

```bash
uv run python -m app.ingestion.catalog.loader data/catalog/catalog.yaml
```

| Fuente | Decisión | Motivo |
|---|---|---|
| `presupuestos_json` | **include** | Fuente principal; tiene PII, así que se seudonimiza (paso 2.5) |
| `transcripciones_txt` | **review** | Un archivo de 2023 sin etiquetas de hablante rompe el parser por defecto |
| `rate_card_xlsx` | **exclude** | `actuality=1`: tarifas de enero de 2024 |

Reglas del contrato: tres decisiones (`review` es la tercera vía, para no colapsar todo a sí o no); si no es `include`, `decision_reason` es obligatorio; nombres en snake_case y únicos (son el identificador del endpoint de ingesta); `extra="forbid"`. La calidad tiene cuatro dimensiones de 1 a 5 (completitud, consistencia, actualidad, fiabilidad) que **no se promedian**: completitud 5 y fiabilidad 1 no es «calidad 3», son datos completos que pueden ser mentira. Excluir con el motivo escrito es disciplina, no desidia: el `git log` del YAML dice quién decidió qué y por qué.

### Paso 2.3 · Ingesta y Document canónico

**Tres capas y un contrato.**

| Capa | Pregunta | Dónde |
|---|---|---|
| Loader | ¿Cómo llego al archivo? (disco hoy; Drive o S3 mañana). Entrega bytes y no sabe qué hay dentro | `app/ingestion/loaders/filesystem.py` |
| Parser | ¿Qué hay dentro? Uno por formato, todos con la misma firma | `app/ingestion/parsers/` |
| **Document** | El contrato común: texto + metadatos. Lo único que verá la Sesión 7 | `app/ingestion/documents/models.py` |

`Document` tiene `extra="forbid"` (si un parser cuela un campo no declarado, Pydantic falla: mejor un error fuerte que uno silencioso), un `id` determinista (fuente + ruta + posición, estable entre re-ingestas) y en `metadata` la fuente, la versión del catálogo, el linaje, la sensibilidad y un `extra` con lo propio del formato. `Parser` es un `Protocol` (tipado estructural, sin herencia): cualquier clase con `parse(blob, context)` vale, y agregar un formato es registrar una clase en `ParserRegistry` (un parser por formato).

**Un parser por formato, cada uno con su estrategia:**

- **JSON → Markdown, no `json.dumps`.** Un JSON no se extrae: se decide cómo representarlo. El embedding entiende mejor `## Cliente · BetaNorte` que `{"client_name": "BetaNorte"}`. El parser no limpia (la moneda `eur` pasa tal cual): eso es el paso 2.4.
- **TXT, un formato con dos modos.** Con etiquetas `[hh:mm:ss] Hablante:` → un Document por turno, con `speaker` y `timestamp`. Sin etiquetas (el archivo de 2023) → un Document por bloque y **sin** `speaker`: no se inventa. Si el archivo viene en Latin-1, se relee así en lugar de llenar el texto de «�».
- XLSX, DOCX y PDF siguen el mismo patrón; como en el curso, hoy no están registrados.

**La ingesta es offline: 202 y un job.** Indexar tarda y la petición no espera.

```bash
curl -X POST localhost:8000/api/v1/ingestion/runs -H 'Content-Type: application/json' \
     -d '{"source_name": "presupuestos_json"}'          # → 202 {job_id, status: pending}
curl localhost:8000/api/v1/ingestion/jobs/<job_id>        # → completed, documents_count: 6
curl localhost:8000/api/v1/ingestion/jobs/<job_id>/documents
```

El router valida la fuente contra el catálogo, crea el job y lanza el orquestador (`app/ingestion/orchestrator.py`) como `BackgroundTask`. **El catálogo manda:** `rate_card_xlsx` y `transcripciones_txt` responden 400 `source_not_included` con el motivo escrito en el YAML, y una fuente desconocida 404 `unknown_source`. El job pasa por `pending → running → completed | failed`.

Diferencias con el curso: los jobs viven en memoria (`app/ingestion/jobs.py`, misma interfaz que el repositorio de Postgres del curso; se pierden al reiniciar); el job guarda también los Documents y `GET /ingestion/jobs/{id}/documents` los muestra (propio, mientras no hay índice); `CATALOG_PATH` e `INGESTION_DATA_ROOT` configuran el catálogo y la raíz de datos.

### Paso 2.4 · Limpieza y validación

El Document garantiza la **forma**; nada garantiza todavía el **contenido**. Cuatro familias de suciedad en nuestros datos:

| Familia | En los datos | Cómo daña al RAG |
|---|---|---|
| Formato heterogéneo | `"eur"` y `"EUR"`; `12/03/2024` y `2024-06-21` | Cada variante es un token distinto |
| Duplicados divergentes | `BUDGET-2024-0005` en v1 y v2 | Se recupera la que se indexó primero |
| Nulos disfrazados | `"client_name": "TBD"`, `"contact": "N/A"` | Se vectorizan como si fueran un dato |
| Fuera de rango | `"total_amount": -50000` | Respuestas muy seguras sobre un absurdo |

**Limpiar y validar son dos pasos distintos** (`app/ingestion/cleaning/`):

1. **Limpieza permisiva que repara y no juzga** (`budget_records.py`, pandas): nulos disfrazados → `NA`, moneda en mayúsculas, fechas con `pd.to_datetime(errors="coerce", dayfirst=True)` (lo inválido pasa a `NaT`), números con `errors="coerce"`, y deduplicación con una **regla de negocio escrita en código**: gana la versión firmada más tarde.
2. **Validación estricta que decide** (`schemas.py`, Pandera v2, `import pandera.pandas as pa`): `BudgetRecord` exige ids con formato, moneda en {EUR, USD, GBP}, monto entre 0 y 10.000.000 y fecha no nula. `strict=True, coerce=False`: el contrato es estricto siempre; lo que se relaja es la política.
3. **Política de tres cubetas** (`policy.py`, `lazy=True` para juntar **todos** los errores y no solo el primero):

| Cubeta | Cuándo | Qué pasa |
|---|---|---|
| Válida | Pasa todos los chequeos | Sigue al Document |
| Cuarentena | Grave pero útil tras revisión (`not_nullable`, como una fecha que no se pudo convertir) | No entra al RAG; espera a un dueño |
| Descartada | Contaminación clara (`greater_than_or_equal_to`, `isin`, `str_matches`) | Fuera, con log |

**Demo** (reproduce la del curso):

```bash
uv run python -m scripts.demo_cleaning_s06
```

6 archivos → 5 filas (el dedup se queda con la v2 de `BUDGET-2024-0005`) → **3 válidas, 1 en cuarentena, 1 descartada**. Se descarta `BUDGET-2024-0004` (−50000). Va a cuarentena `BUDGET-2024-0002`, y no el del «TBD»: pandas infiere el formato de fecha de la primera fila (ISO), la española `12/03/2024` no encaja → `NaT` → falla `not_nullable`. El «TBD» del 0003 pasa porque `client_name` admite nulos. La lección: la limpieza no pudo reparar esa fecha y la validación la cazó; por eso son dos pasos. Para repararla habría que parsear cada formato explícitamente (o `format="mixed"`); lo dejamos como en el curso para que la demo muestre la cuarentena.

### Paso 2.5 · PII y GDPR

**El control de acceso no basta: el vector no sabe qué es sensible.** Tres formas de filtrar datos a través de un RAG: **directa** («¿qué clientes nos contrataron migraciones?» → los nombres, literales en los chunks), **por agregación** (preguntas inocentes que juntas reconstruyen el mapa) y **por inferencia** (tras «[PERSON], CEO de [ORG]» quedan sector, fechas e importes: alcanza para identificar a alguien).

GDPR mínimo: dato personal es lo que identifica a una persona, también por combinación; **seudonimizado sigue siendo dato personal** (hay un mapeo), anonimizado es irreversible; y minimización: el estimador necesita patrones, no nombres reales. **Seudonimizar, no tachar:** cambiar «Javier Romero» por `[PERSON]` rompe la semántica (el curso cita caídas de 15-25% en retrieval); cambiarlo por otro nombre verosímil, y siempre el mismo, la conserva. La protección va **antes** del embedding.

**Piezas** (`app/ingestion/pii/`, basadas en el curso):

| Pieza | Qué hace |
|---|---|
| `analyzer.py` | Presidio conectado a spaCy **en español** (`PRESIDIO_SPACY_MODEL`). Por defecto Presidio usa inglés y sobre nombres españoles devuelve cero personas sin avisar; el pre-flight lo verifica |
| `recognizers.py` | Identificadores del dominio que Presidio no trae: `BUDGET-\d{4}-\d{4}` y `CLI-\d{4}`, con score 0,95 |
| `pseudonymizer.py` | `ConsistentPseudonymizer`: HMAC-SHA256 del valor con un salt (`PSEUDONYM_HASH_SALT`), seudónimo con un generador **por tipo** (Faker `es_ES`: un nombre por un nombre, un email por un email) y reemplazo de derecha a izquierda para no desplazar posiciones |
| `mapping_store.py` | `(tipo, hash) → seudónimo`. Guarda el **hash, nunca el valor**. En memoria (en el curso, Postgres); `MappingStore` es un `Protocol` |

**Demo:**

```bash
uv run python -m scripts.demo_pii_s06
```

Sobre la transcripción de BetaNorte reemplaza 14 entidades: nombres, emails, el presupuesto, el código de cliente y la ciudad. «Javier Romero» aparece varias veces y siempre sale el mismo seudónimo.

**Falsos positivos (el curso avisa que saldrán):** «Quería» y «Diego Marín: Sí» se detectan como personas; el segundo, además, se come la etiqueta del hablante. Es el precio del NER en español. Remedios del curso: subir el umbral, una lista de exclusión o el modelo `es_core_news_lg`. Otro natural en nuestro pipeline: seudonimizar los Documents del paso 2.3 (un turno por Document, con el hablante en los metadatos) en lugar del texto crudo.

**Derecho al olvido (GDPR art. 17), en cinco pasos:** 1) buscar en el almacén los seudónimos de la persona; 2) localizar en el índice los chunks que los contienen; 3) borrarlos del índice vectorial; 4) borrar sus mapeos (si reaparece, recibe un seudónimo nuevo); 5) dejarlo en un registro de auditoría. Hoy están el 1 y el 4 (`pseudonymizer.forget(tipo, valor)`); el 2 y el 3 llegan con el índice de la Sesión 7. Rotar el salt invalida **todos** los mapeos a la vez.

Diferencias con el curso: almacén en memoria (se pierde al reiniciar); si dos detecciones se solapan gana la de mayor score y después la más larga (en el curso `CLI-0078` terminaba reemplazado por un nombre; acá queda como código); los seudónimos de ids salen del Faker sembrado (demo reproducible); y `forget()` por valor.

### Cierre: cinco piezas, el corpus ya es defendible

| # | Pieza | Dónde vive |
|---|---|---|
| 1 | Decisión arquitectónica: RAG | `app/ingestion/architecture.py` |
| 2 | Catálogo versionado, tres fuentes auditadas | `data/catalog/catalog.yaml` + `app/ingestion/catalog/` |
| 3 | Ingesta con Document canónico y endpoint asíncrono | `loaders/`, `parsers/`, `orchestrator.py`, `routers/ingestion.py` |
| 4 | Limpieza, Pandera y reparar / cuarentena / descartar | `app/ingestion/cleaning/` |
| 5 | Seudonimización y tabla de mapeo | `app/ingestion/pii/` |

La exclusión del Excel, la cuarentena, la regla del dedup y el modelo en español tienen su motivo, y está escrito en el repo: eso es data-driven AI. La madurez documental marca el techo de precisión: un RAG directo sobre los documentos tal cual ronda el 60%; catálogo, Document común, limpieza, validación y PII lo llevan hacia el 80%. **Sesión 7:** chunking, embeddings y espacio vectorial (pgvector).

## Sesión 7: chunking y embeddings

De los datos preparados a vectores. Referencia: rama `session_07_live` del curso. Desde esta sesión `app/` está organizado en capas ([ARCHITECTURE.md](ARCHITECTURE.md)) y el RAG vive en `app/generation/rag/`. Los vectores se calculan en memoria y vuelven por HTTP: la persistencia en pgvector y el retriever son de la Sesión 8.

**Embeddings con OpenAI.** Anthropic no tiene API de embeddings, así que este paso usa `text-embedding-3-small` (1536 dimensiones, USD 0,02 por millón de tokens) con `OPENAI_API_KEY`. Sin la clave, los endpoints de embeddings responden 503 con el motivo; el resto del servicio sigue igual.

### Paso 1 · Embedder y similitud coseno

- `generation/rag/embedding/embedder.py` (`OpenAIEmbedder`): manda los textos **por lotes** (100 por llamada, no una llamada por chunk), reintenta con backoff solo ante rate limit y acepta `dimensions` para recortar el vector (Matryoshka: 768 ocupa la mitad con poca pérdida).
- `generation/rag/analysis/similarity.py`: `cosine_similarity` **a mano con `math`**, sin numpy: producto punto dividido por el producto de las normas. Mide el ángulo entre vectores, no su largo.
- `scripts/compare.py`: sanity check entre dos textos.

```bash
uv run python -m scripts.compare --text-a "OAuth 2.0 authentication backend for fintech" \
                                 --text-b "JWT-based authorization service for banking app"
```

### Paso 2 · Pipeline de embeddings

**Datos** (del curso): `data/budgets_sample.json` tiene 17 presupuestos históricos normalizados, cada uno con sus componentes (horas, complejidad, stack); `data/test_queries.json`, las consultas para comparar estrategias en el paso 3. Los schemas (`generation/rag/schemas.py`) validan sectores y complejidad con `Literal` cerrados: un sector mal escrito falla fuerte en lugar de colarse en la metadata.

**Chunker estructural** (`generation/rag/chunking/structural.py`): **confiar en la estructura del documento**, un componente = un chunk, sin cortes por tamaño ni solapamiento. A cada chunk se le antepone un **encabezado con el contexto del presupuesto** (proyecto, sector, año, tecnología principal): sin él, «Authentication backend» pierde de qué cliente y sector es, y textos cortos y genéricos quedan engañosamente cerca en el espacio vectorial. La metadata filtrable (`budget_id`, sector, horas, complejidad) **viaja con el chunk pero no se embebe**. Los tokens se cuentan con `tiktoken` (`cl100k_base`, el tokenizer del modelo de embeddings), igual para todas las estrategias.

Con los datos de ejemplo: 17 presupuestos → **60 chunks, 5.970 tokens: embeberlos todos cuesta USD 0,00012**.

En la Sesión 7 `POST /api/v1/embeddings/ingest` recibía una lista de presupuestos y devolvía los chunks con sus vectores; desde la Sesión 8 persiste un presupuesto por request en pgvector (ver «Paso 4 · Ingesta persistente»).

Diferencias con el curso: prefijo `/api/v1` como el resto de la API; sin `OPENAI_API_KEY` responde 503 con el motivo (el curso, 500 genérico), y si falla la API de embeddings, 502.

### Paso 3 · Estrategias de chunking y comparación

Siete estrategias más el estructural, todas detrás de la misma interfaz `Chunker` (`app/generation/rag/chunking/strategies/`), chunkeando **la misma representación textual** del corpus para que la comparación sea justa:

| Estrategia | Unidad que indexa | Costo extra al chunkear |
|---|---|---|
| `structural` | Un componente, con encabezado de contexto (la de producción) | No |
| `fixed_size` | Ventana fija de 512 tokens con 80 de solapamiento: la línea de base degenerada, corta a mitad de palabra | No |
| `recursive` | Trozos de hasta 512 tokens cortando por párrafo → línea → oración → palabra (langchain-text-splitters): el default razonable | No |
| `sentence_window` | Una oración; guarda ±2 oraciones en `metadata.window_text`. Lo indexado y lo devuelto son distintos a propósito | No |
| `hierarchical` | Dos niveles: padre (el presupuesto entero) e hijos (componentes) con `parent_chunk_id` | No |
| `semantic` | Grupos de oraciones; corta donde la distancia entre oraciones consecutivas supera el percentil 95 | Una pasada de embeddings |
| `propositional` | Hechos atómicos que un LLM extrae de cada componente | Una llamada al LLM por componente |
| `contextual_retrieval` | Cada componente con un párrafo, generado por un LLM, que lo sitúa en su presupuesto (técnica de Anthropic) | Una llamada al LLM por componente |

**El comparador** (`app/generation/rag/analysis/comparison.py`) da dos señales informales: **estadísticas del corpus** (chunks, distribución de tokens, huérfanos de menos de 20 tokens, obesos de más de 800, llamadas y costo de ingesta) y **top-k por coseno** sobre las consultas fijas de `data/test_queries.json`, para juzgar a ojo. Las métricas formales (recall@k, NDCG) son de la Sesión 11. Cada estrategia se chunkea una sola vez por corrida, así pedir estadísticas y consultas no duplica las llamadas caras.

```bash
# Gratis, sin clave: estadísticas de las 5 estrategias locales.
uv run python -m scripts.compare_chunkers --strategies local --show-stats

# Con OPENAI_API_KEY: todas + consultas + reporte (propositional y contextual hacen 60 llamadas cada una).
uv run python -m scripts.compare_chunkers --strategies all --queries all --show-stats --show-top-k 3 \
    --output app/generation/rag/COMPARISON_REPORT.md

# Matryoshka: 1536 frente a 768 dimensiones.
uv run python -m scripts.compare_chunkers --models small-1536,small-768
```

`POST /api/v1/embeddings/compare` hace lo mismo por HTTP (`strategies`, `queries`, `top_k`).

**Lo que ya dicen las estadísticas locales** (17 presupuestos, sin gastar nada):

| strategy | chunks | p50 | p95 | max | huérfanos | obesos |
|---|--:|--:|--:|--:|--:|--:|
| structural | 60 | 78 | 96,5 | 1391 | 0 | 1 |
| fixed_size | 63 | 79 | 108,7 | 512 | 0 | 0 |
| recursive | 23 | 187 | 488,5 | 494 | 1 | 0 |
| sentence_window | 78 | 21 | 82 | 101 | 34 | 0 |
| hierarchical | 77 | 81 | 236,8 | 1472 | 0 | 2 |

El estructural muestra el componente anormalmente largo (1.391 tokens) en lugar de esconderlo; fixed-size lo parte y por eso tiene 63 chunks y no 60; recursive junta varios componentes en trozos grandes (23 chunks); sentence-window produce 34 huérfanos de menos de 20 tokens, precisos pero sin contexto propio (por eso guarda la ventana).

Diferencias con el curso:

- **semantic** sin LangChain: el mismo algoritmo (percentil de distancias entre oraciones) con nuestro embedder y nuestra similitud coseno, en lugar de `langchain-experimental` + `langchain-openai`.
- **propositional** y **contextual_retrieval** van por nuestro wrapper (LiteLLM) con la clave de `LLM_MODEL`: Haiku 4.5 por defecto (el curso usa gpt-4o-mini y claude-sonnet-4-5), configurable con `PROPOSITIONAL_CHUNKER_MODEL` y `CONTEXTUAL_CHUNKER_MODEL`. Para el texto libre de contextual se agregó `generate_text` al wrapper, con las mismas métricas.
- El caché de prompts de contextual retrieval (`cache_control` sobre el documento padre) tiene un mínimo de tokens por bloque; nuestros presupuestos serializados son más cortos, así que con este corpus no se activa. Con documentos reales, sí.
- Oraciones con una regex (`split_sentences`) en lugar de NLTK punkt, que descarga datos en tiempo de ejecución.
- El comparador funciona sin embedder para las estadísticas de las estrategias locales; solo las consultas y semantic necesitan `OPENAI_API_KEY`.

## Sesión 8: pgvector y búsqueda semántica

Persistir el pipeline de la Sesión 7 en PostgreSQL + pgvector y exponer una búsqueda semántica por SQL. Referencias: el ejercicio previo del curso («Migración a pgvector + endpoint de búsqueda») y la rama `session_08_live`.

### Paso 1 · Postgres con pgvector

`docker-compose.yml` levanta solo la base (imagen `pgvector/pgvector:pg16`: Postgres 16 con la extensión `vector` ya compilada, con volumen persistente y healthcheck). El servicio IA sigue corriendo con `uv` y se conecta por `DATABASE_URL` (por defecto `postgresql+asyncpg://estimator:estimator@localhost:5432/estimator`).

```bash
docker compose up -d postgres
docker compose exec postgres psql -U estimator -d estimator -c "SELECT version();"
```

Dependencias nuevas: SQLAlchemy 2, `asyncpg` (el driver async que recomienda SQLAlchemy para Postgres), `pgvector` (registra el tipo `vector` en SQLAlchemy y expone `cosine_distance`, `l2_distance` y `max_inner_product`) y Alembic (migraciones).

### Paso 2 · Alembic (migraciones async)

El esquema de la base se versiona como código: cada cambio es una migración en `alembic/versions/` con `upgrade()` y `downgrade()`, y `alembic upgrade head` deja cualquier base (la tuya, la CI, producción) en la última versión, registrada en la tabla `alembic_version`.

```bash
uv run alembic upgrade head      # aplicar las migraciones
uv run alembic current           # en qué versión está la base
uv run alembic check             # ¿los modelos ORM coinciden con la base?
```

Se inicializó con la plantilla async (`alembic init -t async`, driver `asyncpg`; SQLAlchemy necesita `greenlet` para su motor async, por eso la dependencia es `sqlalchemy[asyncio]`). Dos ajustes en `alembic/env.py`: la URL sale de `DATABASE_URL` (la misma configuración que la app, no un valor fijo en `alembic.ini`), y se registra el tipo `vector` de pgvector en el dialecto; sin eso, al leer la base Alembic no reconoce las columnas vectoriales y `alembic check` genera migraciones incoherentes. `target_metadata` es la metadata de los modelos ORM (`app/generation/rag/store/models.py`, sobre la `Base` de `app/foundation/persistence/database.py`).

### Paso 3 · Esquema: documents + chunks

La migración `0001_initial_schema` activa la extensión `vector` y crea dos tablas con los nombres del enunciado:

| Tabla | Columnas | Índices |
|---|---|---|
| `documents` | `id`, `source_path`, `document_type`, `ingested_at`, `metadata` JSONB | `ix_documents_source_path` |
| `chunks` | `id`, `document_id` → `documents.id` `ON DELETE CASCADE`, `chunk_type`, `content`, `embedding vector(1536)` (nullable), `metadata` JSONB, `created_at` | `ix_chunks_document_id`, `ix_chunks_chunk_type`, `ix_chunks_metadata_gin` (GIN) |

`alembic check` confirma que los modelos ORM y la migración coinciden («No new upgrade operations detected»), y la migración se puede revertir (`alembic downgrade base`). Como la CI no tiene Postgres, los tests revisan los modelos y el SQL que genera la migración en modo offline (`alembic upgrade --sql`), incluido que **no** haya índice vectorial. En los modelos el atributo se llama `metadata_` porque `metadata` está reservado en la clase declarativa de SQLAlchemy; la columna sí se llama `metadata`.

### Paso 4 · Ingesta persistente: `POST /api/v1/embeddings/ingest`

El endpoint deja de devolver chunks y vectores: **persiste un presupuesto** y devuelve identificadores y métricas.

```bash
curl -X POST localhost:8000/api/v1/embeddings/ingest -H 'Content-Type: application/json' -d '{
  "source_path": "data/budgets_sample.json#BUD-2024-001",
  "document_type": "historical_budget",
  "content": { ...el JSON completo del presupuesto... }
}'
# 200 → {"document_id": 1, "chunks_created": 4, "embedding_dimension": 1536, "ingestion_time_ms": 2528}
# 409 → {"detail": "Document already ingested", "document_id": 1}   (mismo source_path)
```

`RagIngestService` (`app/generation/rag/ingest_service.py`) hace todo **dentro de una sola sesión async y una sola transacción**: verifica que el `source_path` no exista (si existe, 409 con el id), crea la fila en `documents` (flush: ya tiene id, sin commit), corre el chunker estructural, embebe **todos los chunks en un lote** y los inserta con `add_all`, y commitea al final. Si la API de embeddings falla después de crear el documento, la transacción se deshace y **no queda un documento huérfano sin chunks** (hay un test que lo verifica contra Postgres). El `ChunkStore` (`store/repository.py`) nunca abre ni commitea sesiones: la transacción es de quien llama. El embedder de OpenAI es síncrono y se corre en un hilo (`asyncio.to_thread`) para no frenar el event loop.

La guarda de duplicados es «chequear y después insertar»: dos ingestas idénticas simultáneas podrían colarse. Alcanza para esta escala; el arreglo robusto sería un índice `UNIQUE` sobre `source_path`.

**Tests contra Postgres real** (`tests/test_rag_ingest_persist.py`): crean una base aparte (`estimator_test`), le aplican la migración y verifican la ingesta, el 409, el rollback y el borrado en cascada, con embeddings falsos. Sin Postgres (la CI) se saltean.

Diferencias con el curso: prefijo `/api/v1`; sin `OPENAI_API_KEY` responde 503 con el motivo y, si falla la API de embeddings o la base, 502 (el curso: 500 genérico); el documento se inserta antes de embeber, siguiendo el orden del enunciado.

### Paso 5 · Búsqueda semántica: `POST /api/v1/search`

```bash
curl -X POST localhost:8000/api/v1/search -H 'Content-Type: application/json' \
     -d '{"query": "REST API with OAuth authentication for fintech sector", "k": 3}'
# → {"query": ..., "k": 3, "search_time_ms": 1173, "results": [
#      {"chunk_id": 1, "document_id": 1, "chunk_type": "budget_component",
#       "content": "...Component: OAuth 2.0 authentication backend...", "distance": 0.3898,
#       "metadata": {"chunk_id": "BUD-2024-001::AUTH-001", "client_sector": "finance", ...}}, ...]}
```

`SemanticRetriever` (`app/generation/rag/retriever.py`) embebe la consulta con **el mismo modelo** que la ingesta (`text-embedding-3-small`; embeddings de modelos distintos no son comparables) y el `ChunkStore` ordena en SQL por `ChunkRow.embedding.cosine_distance(query_vector)`, el operador `<=>` de pgvector: distancia coseno, más chica es más parecido. `k` va de 1 a 50 (fuera de rango, 422) y un corpus vacío devuelve 200 sin resultados. `search_time_ms` incluye el embedding de la consulta: en la prueba real, casi todo el segundo es el viaje a OpenAI.

**Sin índice, sequential scan.** El plan de Postgres lo confirma: `Seq Scan on chunks` y un `Sort` por `embedding <=> $0`, es decir, compara la consulta contra todos los chunks. Con decenas de documentos es aceptable; medirlo así es el punto de partida del vivo.

Diferencias con el curso: prefijo `/api/v1`; sin `OPENAI_API_KEY`, 503 y, si falla la API o la base, 502; la consulta usa `vector` (el `halfvec` de `session_08_live` es un cambio del vivo, bloque 4).

### Paso 6 · `query_examples.py` y las decisiones de esquema

```bash
docker compose up -d postgres && uv run alembic upgrade head
uv run uvicorn app.main:app --port 8000                       # en otra terminal
uv run python -m scripts.query_examples | tee output_examples.txt
```

El script ingiere `data/budgets_sample.json` (17 presupuestos → 60 chunks; idempotente: los ya ingeridos dan 409 y se saltean) y llama a `POST /api/v1/search` con cinco consultas. Imprime el top-5 con `chunk_id`, distancia (4 decimales), `chunk_type`, el id trazable, el nombre del componente y los primeros 120 caracteres del contenido. La salida real está en [`output_examples.txt`](output_examples.txt):

| Ángulo | Consulta | Top-1 (distancia) | Lectura |
|---|---|---|---|
| Match directo | REST API … JWT … financial sector | OAuth 2.0 authentication backend (0,4109) | Encuentra el componente esperado |
| Reformulación | secure backend … token-based access … banking | El mismo (0,4074) | Captura significado, no palabras: sin compartir «OAuth», «JWT» ni «fintech», queda incluso más cerca |
| Dominio distinto | mobile application for restaurant reservations | Delivery slot booking (0,5691) | Lo más parecido que hay (reservas de turnos), pero lejos: su mejor resultado está más lejos que el quinto de las dos primeras consultas (0,5257 y 0,5363) |
| Ambigua | integration with external system | SCADA dashboard integration (0,5980) | Sin ganador: los cinco primeros entre 0,598 y 0,615 |
| Muy específica | monolith to microservices … Kubernetes | Anti-corruption layer to legacy channels (0,5617) | Encuentra el presupuesto de descomposición del monolito, con su segundo componente (strangler migration) en el puesto 2 |

**(a) ¿Por qué dos tablas y no una?** Un presupuesto produce N chunks. Con una sola tabla, la metadata del documento (origen, tipo, fecha) se repetiría en cada fila: más datos, y si cambia hay que actualizarla N veces sin que la base lo garantice. Con `documents` → `chunks` y `ON DELETE CASCADE`, la procedencia vive una sola vez, la integridad referencial la asegura Postgres y borrar un presupuesto borra sus chunks.

**(b) ¿Por qué metadata como JSONB y no como columnas?** Lo estable va en columnas tipadas (`document_type`, `chunk_type`, fechas). Lo variable o lo que el chunker enriquece (sector, tecnología, horas, complejidad, el id trazable) cambia con cada estrategia de chunking: en JSONB se agrega sin migrar el esquema, y el índice GIN permite consultar por cualquier clave (`metadata->>'client_sector'`). Si un campo se vuelve estable y se filtra siempre, se promueve a columna.

**(c) ¿Por qué `cosine_distance` y no L2 ni producto interno?** Los embeddings de OpenAI vienen normalizados (norma 1), así que los tres dan el mismo ranking. Elegimos coseno por ser la convención en RAG y, sobre todo, para alinear la consulta con la operator class `vector_cosine_ops` del índice HNSW del vivo: si el operador de la consulta (`<=>`) no coincide con el del índice, Postgres **ignora el índice sin avisar** y vuelve al sequential scan.

**(d) ¿Por qué todavía no hay índice vectorial?** A propósito. Con 60 chunks el sequential scan (comparar la consulta contra todos) es exacto y rápido: los ~400 ms de cada búsqueda son casi todos el viaje a OpenAI. Medir así primero da la línea de base; el índice HNSW es aproximado (cambia exactitud por velocidad) y sus parámetros (`m`, `ef_construction`, `ef_search`) solo se pueden ajustar con números de antes y después, que es lo que se hace en el vivo.

### Vivo · bloque 1: línea de base y tuning de Postgres

Antes de crear un índice hay que medir **sin** él. Con los 60 chunks reales un sequential scan tarda ~3 ms y no hay nada que mejorar, así que se engorda el corpus con chunks sintéticos **con embeddings reales** (vectores al azar no tendrían la geometría del corpus: el recall y los vecinos cercanos no significarían nada).

```bash
uv run python -m scripts.measure_baseline_s08                     # latencia SQL de las 5 consultas
uv run python -m scripts.insert_synthetic_chunks_s08 30000 --seed 8
uv run python -m scripts.report_index_sizes_s08                   # índices: tipo, tamaño, uso
```

`measure_baseline_s08` embebe las cinco consultas de `query_examples` **una vez** y mide solo el SQL (el mismo `ChunkStore.search` de `/search`): el viaje a OpenAI no lo cambia ningún índice. Los sintéticos cuelgan de un documento `document_type = 'synthetic_test'` y se borran en cascada con `DELETE FROM documents WHERE document_type = 'synthetic_test';`.

| Corpus | Latencia SQL media (sin índice) |
|---|--:|
| 60 chunks reales | ~3 ms |
| 30.060 chunks (tabla de 248 MB) | **~141 ms** |

La carga de 30.000 chunks tardó 236 s y costó USD 0,024 (1,18 M tokens).

**Tuning de Postgres** (`docker-compose.yml`), pensado para construir y consultar índices HNSW:

| Parámetro | Valor | Para qué |
|---|---|---|
| `maintenance_work_mem` | 512MB | Memoria de `CREATE INDEX`, `VACUUM` y `REINDEX` (default 64 MB). Si el grafo HNSW no entra, el build sigue en disco y es mucho más lento |
| `max_parallel_maintenance_workers` | 2 | Procesos que ayudan a construir el índice en paralelo |
| `shm_size` (Docker) | 1gb | Memoria compartida para esos workers; el default de Docker (64 MB) hace fallar los builds en paralelo |
| `shared_buffers` | 512MB | Caché propia de Postgres: que el grafo del índice viva en RAM. En producción, ~25% de la RAM |
| `effective_cache_size` | 1536MB | Pista para el planificador sobre cuánto cabe en memoria; con más, se anima a usar índices. ~75% de la RAM |
| `work_mem` | 64MB | Memoria por operación dentro de una consulta (el `Sort` del sequential scan). Se usa por operación y por conexión: moderado |
| `random_page_cost` | 1.1 | Costo relativo de una lectura al azar (la de un índice). El default (4) es para discos mecánicos; en SSD, ~1,1. Ver bloque 2 |

Valores conservadores de desarrollo; en producción escalan con la RAM del servidor. Recrear el contenedor no borra datos (viven en el volumen).

### Vivo · bloque 2: índice HNSW y el antipatrón del operador

```bash
docker compose exec -T postgres psql -U estimator -d estimator < scripts/sql_s08/01_create_hnsw.sql
docker compose exec -T postgres psql -U estimator -d estimator < scripts/sql_s08/02_test_antipatron.sql
uv run python -m scripts.measure_baseline_s08 && uv run python -m scripts.report_index_sizes_s08
```

`01_create_hnsw.sql` crea `chunks_embedding_idx` con `USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128)`: `m` son las conexiones por nodo del grafo (más recall, más memoria), `ef_construction` los candidatos al construir (mejor grafo, build más lento; el default de pgvector es 64) y `vector_cosine_ops` la operator class de coseno, que tiene que coincidir con el `<=>` de las consultas. Sobre 30.060 chunks se construyó en **29 s** y ocupa **235 MB**, casi lo mismo que la tabla (248 MB): HNSW no es gratis.

| | Latencia SQL media | Plan |
|---|--:|---|
| Sin índice | ~141 ms | `Seq Scan` + `Sort` |
| Con HNSW | **~3,6 ms** (~39× más rápido) | `Index Scan using chunks_embedding_idx` |

**El antipatrón silencioso** (`02_test_antipatron.sql`): con `<=>` la consulta usa el índice (18 ms); con `<->` (distancia L2, que no coincide con `vector_cosine_ops`) Postgres hace **sequential scan sin ningún error ni aviso** (2.943 ms). Solo lo delatan `EXPLAIN ANALYZE` o las estadísticas: un índice vectorial con `idx_scan = 0` después de servir búsquedas es casi siempre esto.

**Hallazgo propio: el planificador no usaba el índice.** Recién creado, incluso la consulta con `<=>` hacía sequential scan (`idx_scan = 0`). Con `enable_seqscan = off` el índice funcionaba (46 ms), así que el problema era la estimación de costos: cada vector de 1536 dimensiones ocupa ~6 KB y Postgres lo guarda en **TOAST**, fuera de la tabla principal (11 MB de tabla contra 238 MB de TOAST). El planificador estimaba el sequential scan sobre esos 11 MB, sin el costo de leer los vectores, y le parecía más barato que el índice. La corrección es **`random_page_cost = 1.1`** en el `docker-compose`: el default (4) modela discos mecánicos; en SSD lo estándar es ~1,1, y con ese valor el planificador elige el HNSW. El índice vive solo en la base (se crea con el snippet, como en el vivo del curso).

### Vivo · bloque 3: barrido de `ef_search` y un hallazgo (nodos inalcanzables)

```bash
uv run python -m scripts.sweep_ef_search_s08          # recall@5
uv run python -m scripts.sweep_ef_search_s08 --k 10   # recall@10
```

HNSW es **aproximado**: no garantiza devolver los k vecinos exactos. `hnsw.ef_search` es cuántos candidatos explora cada búsqueda (default 40): más candidatos, más recall y más latencia. El script toma como **verdad de fondo** un sequential scan forzado (`SET LOCAL enable_indexscan = off`, exacto por definición), barre `ef_search` en 10, 20, 40, 80, 120 y 200, y marca con ★ el valor más chico con recall a menos de 0,005 del mejor.

**Lo que esperábamos:** el recall sube con `ef_search` hasta saturar y la latencia sigue creciendo; se elige el codo de la curva.

**Lo que salió:** recall **0,960 plano** en todos los valores (con k=5 y k=10) y latencias de 3 a 6 ms. La curva no tiene codo porque el problema no era de exploración. Investigando:

1. La consulta del monolito pierde siempre su mejor resultado: el chunk real 54 («Anti-corruption layer to legacy channels», distancia 0,5617). El índice devuelve los cinco sintéticos que le siguen (0,5905 en adelante), **incluso con `ef_search = 1000`**, el máximo.
2. **Nodos inalcanzables:** buscando cada chunk real con **su propio vector** (debería volver él mismo, a distancia 0), **39 de 60 no se encuentran** con `ef_search = 40`, y 20 siguen sin encontrarse con 1000 (`scripts/sql_s08/06_reachability.sql`). El índice devuelve un sintético a ~0,25.
3. Los vectores están sanos (norma 1, 1536 dimensiones). Un índice con `m = 32, ef_construction = 256` casi no mejora (35 inalcanzables) y tarda el doble en construirse (58 s).

**Explicación probable** (no confirmada del todo): los 30.000 sintéticos salen de 5 plantillas con pocos rellenos, son casi duplicados y forman un bloque muy denso, 500 veces más grande que el corpus real. Al construir el grafo, cada nodo se queda con sus vecinos más cercanos y se poda el resto: las conexiones **hacia** los nodos reales, más lejanos, se sacrifican a favor de sintéticos casi idénticos. Los nodos reales quedan sin aristas de entrada y la búsqueda no llega a ellos. Es un fenómeno conocido de HNSW (nodos inalcanzables), agravado por una distribución de datos que no se parece a la real.

**La lección de operación:** un índice puede ser rápido y **perder los mejores resultados sin ningún aviso**. Por eso el recall se mide sobre **consultas y datos reales**, contra búsqueda exacta, y no solo la latencia; y por eso un corpus sintético para pruebas de carga tiene que parecerse en distribución al real. Para seguir midiendo `ef_search` con sentido haría falta un corpus sintético más variado (o un corpus real grande). Las mediciones de este tipo quedaron empaquetadas en **pgvector-health**, una herramienta aparte y reutilizable (proyecto propio, sin dependencias con el estimador): CLI e interfaz web local que miden el inventario de índices, si el planificador usa el índice, los nodos inalcanzables y el recall con barrido de `ef_search`, con recomendaciones. Sobre esta base, con la muestra de los 60 chunks reales, confirma el hallazgo: 39 inalcanzables y recall@5 de 0,43 a 0,68 con `ef_search` de 10 a 400 (una muestra al azar, casi toda sintética, da 0,99).

Al terminar el vivo, los sintéticos se borran (`DELETE FROM documents WHERE document_type = 'synthetic_test';`) y se reconstruye el índice.

### Vivo · bloque 4: índice `halfvec` (la mitad de espacio, los mismos resultados)

```bash
docker compose exec -T postgres psql -U estimator -d estimator < scripts/sql_s08/03_create_halfvec.sql
uv run python -m scripts.compare_indexes_s08
```

`halfvec` guarda cada componente en **16 bits** (media precisión) en lugar de 32. La columna `embedding` no cambia: sigue en `vector(1536)` con precisión completa, y solo el **índice** se construye sobre la expresión casteada, `USING hnsw ((embedding::halfvec(1536)) halfvec_cosine_ops)`. Dos detalles: el doble paréntesis (es un índice de **expresión**) y la operator class de `halfvec`. La consecuencia: solo lo usan consultas que ordenen por **la misma expresión**; `ORDER BY embedding <=> ...` sin cast sigue yendo al índice `vector`.

| | Tamaño | Construcción | Resultados (5 consultas, top-5) | Latencia |
|---|--:|--:|---|--:|
| `chunks_embedding_idx` (vector) | 235 MB | 29 s | referencia | 3,6-5,3 ms |
| `chunks_embedding_halfvec_idx` | **117 MB** | 22 s | **25 de 25 iguales** (solo cambia el orden entre empates) | 2,2-5,2 ms |

La mitad de espacio con los mismos resultados: con embeddings normalizados como los de OpenAI, la media precisión no cambia el ranking. Y con la misma RAM entra en caché un índice del doble de vectores. `compare_indexes_s08.py` elige cada índice sin borrar nada (por la expresión de la consulta) y verifica con `EXPLAIN` que cada plan usa el esperado. Ojo: todos los top-5 son sintéticos, por el problema de nodos inalcanzables del bloque 3.

**Aplicado a la búsqueda con dos parámetros nuevos** (en el curso, «applied halfvec to search» cambia el código; acá es configurable):

- **`RAG_SEARCH_PRECISION`** (`vector` por defecto, o `halfvec`): con `halfvec`, `ChunkStore.search` ordena por `embedding::halfvec(1536)` y usa el índice halfvec. Si ese índice no existe, la búsqueda igual funciona (sequential scan).
- **`HNSW_EF_SEARCH`** (vacío por defecto = el default de pgvector, 40): se fija en **cada conexión** de la app (`server_settings` de asyncpg, en `app/foundation/persistence/database.py`). Antes no había forma de cambiarlo sin tocar código.

### Vivo · bloque 5: monitoreo y mantenimiento

Un índice no se crea y se olvida: hay que **ver** si se usa y **mantenerlo** a medida que el corpus cambia.

```bash
docker compose exec -T postgres psql -U estimator -d estimator < scripts/sql_s08/04_monitoring_queries.sql
uv run python -m scripts.insert_synthetic_chunks_s08 100 --seed 85   # simula que el corpus crece
docker compose exec -T postgres psql -U estimator -d estimator < scripts/sql_s08/05_maintenance_cycle.sql
```

**Monitoreo** (`04_monitoring_queries.sql`). La consulta de referencia, para correr cada vez que algo esté «inexplicablemente lento»:

```sql
SELECT indexrelname AS index_name, idx_scan AS scans, last_idx_scan AS last_used,
       pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes
WHERE relname = 'chunks'
ORDER BY idx_scan DESC;
```

| Índice | Scans | Tamaño | Lectura |
|---|--:|--:|---|
| `chunks_pkey` | 5.513 | 680 kB | |
| `chunks_embedding_idx` (HNSW `vector`) | 5.279 | 235 MB | Se usa: el operador `<=>` coincide con `vector_cosine_ops` |
| `ix_chunks_chunk_type` | 97 | 216 kB | |
| `chunks_embedding_halfvec_idx` (HNSW `halfvec`) | 16 | 117 MB | Solo lo usan las consultas con `RAG_SEARCH_PRECISION=halfvec` |
| `ix_chunks_document_id` | 0 | 216 kB | Sin uso todavía (lo usaría un filtro o un `JOIN` por documento) |
| `ix_chunks_metadata_gin` | 0 | 3,4 MB | Sin uso todavía: lo van a usar los filtros de metadata de la sesión 9 (`metadata @> ...`) |

`scans = 0` en un índice **vectorial** después de servir búsquedas es la señal del antipatrón del bloque 2 (operador desalineado) o de `random_page_cost` alto con los vectores en TOAST. Por eso el script también muestra la operator class de cada índice vectorial. Agregué dos consultas propias:
- **Índices inválidos:** un `CREATE INDEX` o `REINDEX ... CONCURRENTLY` que se corta a la mitad deja un índice `INVALID`. Ocupa espacio y se actualiza en cada escritura, pero el planificador no lo usa. Resultado: ninguno.
- **Tabla contra TOAST:** 11 MB de tabla, 238 MB de TOAST (los vectores) y **357 MB de índices**. Los índices ya ocupan más que los datos.

**Mantenimiento** (`05_maintenance_cycle.sql`), después de insertar 100 chunks sintéticos (17 s, USD 0,0001):

| Paso | Qué hace | Cuándo | Medido |
|---|---|---|--:|
| `ANALYZE chunks` | Recalcula las estadísticas del planificador (filas, distribución de valores). No bloquea | Después de cada carga grande, siempre | 8 s |
| `VACUUM (VERBOSE, ANALYZE) chunks` | Además, recupera el espacio de las filas muertas que dejan `UPDATE` y `DELETE`. Acá no había nada que recuperar (casi todo son `INSERT`): lo importante es el hábito | Autovacuum bien configurado (o semanal) | 1,6 s |
| `REINDEX INDEX CONCURRENTLY chunks_embedding_halfvec_idx` | Reconstruye el grafo HNSW sin bloquear búsquedas: crea un índice nuevo en paralelo y lo intercambia de forma atómica. Ocupa el doble de espacio mientras dura | Mensual, o cuando se degradan el recall o la latencia | 20,5 s |

Lo que se observó:
- **`ANALYZE` no fue instantáneo (8 s):** la muestra de estadísticas es de 30.000 filas (toda la tabla) y para cada una lee el vector del TOAST. El `ANALYZE` dentro del `VACUUM`, con todo ya en caché, tardó una fracción de eso.
- **`last_analyze` cambió** y `n_live_tup` pasó de 30.060 a 30.160.
- **`REINDEX CONCURRENTLY` conserva las estadísticas de uso** (Postgres 16): `idx_scan` siguió en 16. El índice quedó válido y del mismo tamaño (118 MB).

**Por qué HNSW necesita `REINDEX`:** cada `INSERT` agrega un nodo al grafo existente, pero no lo reconstruye. Cada `DELETE` deja huecos que `VACUUM` repara. Con muchos cambios el grafo se degrada: peor recall y más latencia. Reconstruirlo lo deja como recién creado. Ojo: no arregla los nodos inalcanzables del bloque 3, porque esos salen de la **distribución** de los datos, no del desgaste.

### Dónde se aplica cada parámetro (llevar a la solución lo probado)

Lo que se prueba con los scripts del vivo o con **pgvector-health** se aplica en estos lugares del estimador:

| Parámetro | Qué es | Dónde vive | Cómo se cambia |
|---|---|---|---|
| **`ef_search`** | Candidatos que explora HNSW por búsqueda (recall contra latencia) | `.env` → `HNSW_EF_SEARCH`; se aplica en `server_settings()` de [`app/foundation/persistence/database.py`](app/foundation/persistence/database.py) | `HNSW_EF_SEARCH=80` y reiniciar la app. Sin reiniciar, para probar: `SET hnsw.ef_search = 80;` en psql |
| **Precisión del índice** (`vector` o `halfvec`) | Qué índice usa la búsqueda | `.env` → `RAG_SEARCH_PRECISION`; la expresión está en `distance_expression()` de [`app/generation/rag/store/repository.py`](app/generation/rag/store/repository.py) | `RAG_SEARCH_PRECISION=halfvec` (con el índice de `scripts/sql_s08/03_create_halfvec.sql` creado) |
| **Métrica** (coseno, L2, producto interno) | Operador de la consulta | `distance_expression()` en [`repository.py`](app/generation/rag/store/repository.py) (`cosine_distance`) **y** la operator class del índice en `scripts/sql_s08/01_create_hnsw.sql` / `03_create_halfvec.sql` | En los **dos** lugares a la vez: `cosine_distance` ↔ `vector_cosine_ops`, `l2_distance` ↔ `vector_l2_ops`, `max_inner_product` ↔ `vector_ip_ops`. Si no coinciden, el índice se ignora sin aviso |
| **`m` y `ef_construction`** | Conexiones por nodo y candidatos al construir el grafo | La línea `WITH (m = 16, ef_construction = 128)` de `scripts/sql_s08/01_create_hnsw.sql` y `03_create_halfvec.sql` | Editar el `WITH (...)` y reconstruir: `DROP INDEX ...` + el `CREATE INDEX` (o `REINDEX` para el mismo valor) |
| **k** | Cuántos chunks devuelve la búsqueda | Default de `k` en `SearchRequest` de [`app/generation/rag/schemas.py`](app/generation/rag/schemas.py) (5, entre 1 y 50); `TOP_K` en `scripts/query_examples.py` | Lo manda quien llama en `POST /api/v1/search` (`{"k": 5}`); el default se cambia en el schema |
| **Segmento a evaluar** (el `--where` de la herramienta) | El grupo de chunks | Columna `chunk_type` de `ChunkRow` en [`app/generation/rag/store/models.py`](app/generation/rag/store/models.py); los reales son `budget_component` (`BUDGET_COMPONENT` en `repository.py`) y los sintéticos `synthetic` | En la herramienta: `--where "chunk_type = 'budget_component'"`. Para filtrar en la búsqueda, un `WHERE chunk_type = ...` en `ChunkStore.search` (es un tema del vivo que el ejercicio pedía no adelantar) |
| **Dimensión del vector** | 1536 (`text-embedding-3-small`) | `EMBEDDING_DIMENSION` en `models.py`, la migración `alembic/versions/0001_initial_schema.py` y el `halfvec(1536)` de los SQL | No se cambia en caliente: implica una migración nueva y **re-embeber todo el corpus** |
| **`random_page_cost`** | Cuánto cree Postgres que cuesta leer «al azar» (decide si usa el índice) | `-c random_page_cost=1.1` en [`docker-compose.yml`](docker-compose.yml) | Editar y `docker compose up -d postgres` (recrea el contenedor; los datos quedan en el volumen). Para probar sin reiniciar: `SET random_page_cost = 1.1;` |
| **Memoria de Postgres** (`shared_buffers`, `effective_cache_size`, `work_mem`, `maintenance_work_mem`, workers paralelos, `shm_size`) | Caché, memoria por operación y por build de índice | Bloque `command:` y `shm_size` del servicio `postgres` en [`docker-compose.yml`](docker-compose.yml) | Editar y `docker compose up -d postgres`. En producción se dimensionan según la RAM del servidor |
| **Mantenimiento** (`ANALYZE`, `VACUUM`, `REINDEX`) | Estadísticas del planificador, espacio de filas muertas y salud del grafo HNSW | Automático: autovacuum (parámetros `autovacuum_*`, agregables como flags `-c` en el `command:` de [`docker-compose.yml`](docker-compose.yml)). A mano: [`scripts/sql_s08/05_maintenance_cycle.sql`](scripts/sql_s08/05_maintenance_cycle.sql) | `ANALYZE` después de cada carga grande; `REINDEX INDEX CONCURRENTLY` mensual o ante degradación medida con [`04_monitoring_queries.sql`](scripts/sql_s08/04_monitoring_queries.sql) y la herramienta |

**Regla práctica para llevar un valor probado:** primero probalo en una sesión (`SET ...` en psql o con la herramienta), medí antes y después con la misma muestra (misma semilla), y recién entonces llevalo al `.env`, a los SQL del índice o al `docker-compose.yml`. Los cambios de índice (`m`, `ef_construction`, precisión, métrica) implican reconstruirlo; los de `ef_search` y `random_page_cost`, no.

## Sesión 9: RAG de punta a punta

### Ejercicio previo: diagnóstico arquitectónico

Antes de construir el flujo RAG, se pasó una transcripción real por el sistema tal como quedó en la Sesión 8 para ver dónde se rompe. El diagnóstico completo está en [arquitectura-actual.md](arquitectura-actual.md): diagrama actual, trace anotado, cinco fallos y la arquitectura propuesta.

```bash
uv run python -m scripts.trace_s09 examples/transcripts/02_ambiguous.txt
```

- [`scripts/trace_s09.py`](scripts/trace_s09.py): script de cliente. Embebe la transcripción, llama a `POST /api/v1/search` y, si el endpoint la rechaza, corre el mismo `SemanticRetriever` sin la validación HTTP. No agrega comportamiento al servicio.
- [`examples/transcripts/`](examples/transcripts/): las tres reuniones del curso (clara, ambigua y difícil) y la plantilla del entregable.

Lo que mostró el trace sobre el corpus real (17 presupuestos, 60 chunks):

| Observación | Dato |
|---|---|
| El endpoint rechaza transcripciones | 422: `query` admite hasta 2000 caracteres y las tres transcripciones lo superan |
| Distancias comprimidas | Top-5 entre 0.608 y 0.644; el corpus entero entre 0.608 y 0.775 |
| Resultados clónicos | 4 de 5 del mismo presupuesto (`BUD-2024-005`) |
| Lo útil queda afuera | El MVP de 160 h (`BUD-2024-017`), el de escala parecida al cliente, aparece desde el puesto 7 |
| Contraprueba con un brief en inglés técnico | Mejor distancia 0.443 (−0.165), el MVP entra al top-5, 3 presupuestos distintos |

Conclusión: la información está en el corpus; lo que falla es usar la transcripción como consulta. Por eso la primera pieza de la sesión es la reformulación de la consulta.

### Vivo · paso 1: corpus por tareas

La estimación de esta sesión desglosa el proyecto en **módulos → tareas** («Checkout & Cart → Cart & checkout flow · 27 h»). Para fundamentar cada tarea hace falta evidencia histórica del mismo tamaño, y el corpus de la Sesión 8 tiene componentes enteros de 60 a 300 h.

[`scripts/build_task_corpus.py`](scripts/build_task_corpus.py) genera proyectos históricos sintéticos divididos en módulos y tareas, sin llamar al LLM y con semilla fija: correrlo de nuevo da el mismo corpus, y la ingesta responde 409 a lo que ya está.

```bash
uv run python -m scripts.build_task_corpus --generate-only   # escribe data/task_corpus.json
uv run uvicorn app.main:app --port 8000                       # en otra terminal
uv run python -m scripts.build_task_corpus --ingest-only     # lo carga en pgvector
```

| Pieza | Cambio | Por qué |
|---|---|---|
| `BudgetComponent.module` | Campo opcional en [`schemas.py`](app/generation/rag/schemas.py) | Cada tarea sabe a qué bloque funcional pertenece |
| Chunker estructural | Agrega `Module: …` al texto embebido y `module` a la metadata, **solo si el componente lo trae** | Los 60 chunks de la Sesión 8 quedan idénticos: no hay que re-embeberlos |
| `IngestRequest.chunk_type` | Opcional, default `budget_component`; solo minúsculas, números y `_` | Las tareas se graban como `historical_task` en la columna indexada `chunk_type`, para poder filtrarlas en el retriever |
| `data/task_corpus.json` | 12 proyectos, **237 tareas** de 12 a 69 h, en 15 módulos y 4 sectores | Evidencia con la granularidad de la estimación |

Se borra en cualquier momento: `DELETE FROM documents WHERE document_type = 'historical_task_breakdown';` (los chunks caen en cascada).

**Qué cambió en el trace** (mismo `02_ambiguous.txt`, corpus de 297 chunks):

| Consulta | Top-3 | Lectura |
|---|---|---|
| Transcripción cruda | 3 × «Discovery & requirements» (workshops y definición de alcance), 0.575–0.587 | El vector de una reunión se parece a… la tarea de *hacer reuniones*. Prueba más del Fallo 1: la transcripción describe la conversación, no el producto |
| Brief manual en inglés | 5 × «Checkout & Cart», incluida «Promotions & coupons: … loyalty points», 0.420–0.434 | El pedido de fidelización, que en el corpus de la Sesión 8 no tenía ninguna evidencia, ahora la tiene |

### Vivo · paso 2: reformulación de la consulta

Primera etapa del RAG: la transcripción cruda se convierte en un **brief estructurado** (`EstimationQuery`) y, con él, en una consulta corta en inglés técnico, que es lo que se embebe.

```
transcripción ──► LLM + Instructor ──► EstimationQuery ──► compose_search_text ──► embedding
 (2000-3000 chars)  (prompt versionado)   function, features,    "Online store for a…        (~300 chars)
                                          technologies, sector…   Features: … For the
                                                                  ecommerce sector."
```

| Pieza | Dónde | Qué hace |
|---|---|---|
| `EstimationQuery` | [`schemas.py`](app/generation/rag/schemas.py) | `function`, `features`, `technologies`, `sector`, `scale`, `country`, `regulations`, `constraints`. `sector` usa el mismo `Literal` que el corpus, así sirve directo como filtro en el paso siguiente |
| Prompt versionado | [`prompts/query_reformulation/v1/`](app/foundation/prompts/query_reformulation/v1/) | `system.j2` (extracción) y `rewrite.j2` (fallback). Regla central: ante la duda, campo vacío; un campo inventado es peor que uno vacío |
| `reformulate_query` | [`query_reformulator.py`](app/generation/rag/query_reformulator.py) | Escalón 1: extracción con Instructor. Escalón 2: si falla, reescritura libre en una oración (log `reformulation_fallback`). Si también falla: `ReformulationError` |
| `compose_search_text` | idem | Arma el texto a embeber con `function`, `features`, `technologies`, `sector` y `regulations`. Deja afuera `scale`, `country` y `constraints`: no aparecen en los chunks y diluyen el vector (siguen en el brief para la generación) |
| `REFORMULATION_MODEL` | `.env` | Modelo del reformulador (vacío = `LLM_MODEL`) |

**Diferencias con el curso.** Agregamos `features`: el schema del curso no lo tiene, y sin él lo que el cliente pide («loyalty points», «card checkout») se pierde al armar la consulta. `sector` está cerrado a los valores del corpus en vez de texto libre, así no hace falta mapearlo después. Usamos nuestro wrapper (Instructor + LiteLLM) en lugar de la Responses API.

**Medición: tres caminos sobre las mismas transcripciones.** El bloque central del vivo. Misma base (297 chunks), mismo embedder y sin filtros; lo único que cambia es la consulta:

```bash
uv run python -m scripts.compare_reformulation_s09
```

| Transcripción | Consulta | Chars | Mejor distancia | Media top-5 | Ruido «Project Management» en top-10 |
|---|---|---|---|---|---|
| 01 clara (finance) | cruda | 1975 | 0.415 | 0.442 | 10% |
| | **estructurada** | 431 | **0.155** | **0.226** | 0% |
| | HyDE | 1773 | 0.256 | 0.295 | 0% |
| 02 ambigua (ecommerce) | cruda | 2854 | 0.575 | 0.592 | 30% |
| | **estructurada** | 200 | 0.456 | 0.467 | 0% |
| | HyDE | 1672 | **0.369** | **0.377** | 0% |
| 03 difícil (healthcare) | cruda | 2397 | 0.477 | 0.487 | 50% |
| | **estructurada** | 321 | **0.262** | **0.267** | 0% |
| | HyDE | 1723 | 0.267 | 0.270 | 0% |

Lectura:

- **La transcripción cruda siempre pierde.** Cuanto más divaga la reunión, más tareas de «Discovery & requirements» trae (10% → 30% → 50%): se parece a *una reunión*, no al producto.
- **Estructurada y HyDE quedan parejas.** HyDE gana en la ambigua porque escribe un documento con la misma forma que los chunks («Component… Tech stack… hours»), y eso acerca por forma, no solo por contenido. Pero la estructurada es 5 a 8 veces más corta, deja un JSON que se puede inspeccionar y su `sector` sirve para filtrar. Por eso el servicio usa la estructurada y HyDE queda solo como contraste, igual que en el curso.
- **El sector acertó en el 100% de los top-10 con las tres consultas**, porque el corpus está bien separado por sector. Los filtros del paso siguiente no son para este caso, sino para cuando el corpus crezca y los sectores se mezclen.
- **Iteración del prompt (v1).** En la primera corrida el brief traía «Tech stack: email notifications» (una feature, no una tecnología) y como restricción «Estimation due within one week» (logística de la reunión). Ajustamos las reglas de `technologies`, `constraints` y de qué hacer con las features dudosas (se incluyen como escenarios; solo se excluyen las descartadas). Las distancias variaron ±0.02 entre corridas: el LLM no es determinístico, así que una diferencia de ese tamaño no es una mejora.
- **Fallback:** 0 de 6 llamadas. El curso marca más de un 5% como señal de un problema con el prompt o el schema.

### Vivo · paso 3: retriever con umbral, filtros y soft-fail

`/api/v1/search` (Sesión 8) devuelve siempre los k más parecidos, aunque ninguno sirva. El retriever de la Sesión 9 separa **lo parecido de lo relevante**:

```
consulta ──► embedding ──► WHERE filtros ──► ORDER BY distancia LIMIT k ──► distancia < umbral ──► chunks
                           (sector, tipo,     (índice HNSW)                   (en Python,          │
                            año)                                              después del LIMIT)   └─ ninguno → [] + low_confidence
```

```bash
curl -s -X POST http://localhost:8000/api/v1/retrieval/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Online store. Features: card payment checkout, loyalty points.",
       "filters": {"sectors": ["ecommerce"], "chunk_types": ["historical_task"]}}' | jq
```

| Pieza | Dónde | Decisión |
|---|---|---|
| `RetrievalFilters` | [`schemas.py`](app/generation/rag/schemas.py) | `sectors`, `chunk_types`, `year_min`, `year_max`; todos opcionales. `from_query(brief)` arma el filtro de sector a partir del reformulador |
| `ChunkStore.search_filtered` | [`repository.py`](app/generation/rag/store/repository.py) | Filtros en el `WHERE`: el sector con `metadata @> {...}`, que puede usar el índice GIN (un `->>` no lo usa). **El umbral no va en el SQL** |
| `SemanticRetriever.retrieve` | [`retriever.py`](app/generation/rag/retriever.py) | Umbral estricto (`<`) después del `LIMIT`. Si nada pasa: `chunks: []`, `low_confidence: true` y un 200 (soft-fail, no error). Fallas de base o de embeddings → `RetrievalError` → 502 |
| `POST /api/v1/retrieval/search` | [`app/api/retrieval.py`](app/api/retrieval.py) | `top_k` y `distance_threshold` opcionales; sin ellos usa `RAG_TOP_K` y `RAG_DISTANCE_THRESHOLD`. Autenticación y rate limiting llegan en el paso de la capa de datos |

**Por qué el umbral va después del `LIMIT`:** con los *iterative scans* de pgvector 1.0, un `WHERE distancia < umbral` que deja pasar menos de k filas hace que el índice siga buscando hasta 20.000 tuplas. Con pgvector-health medimos 300–2500 ms así, contra 2–13 ms con el umbral después del `LIMIT`. Los filtros de metadata sí van en el `WHERE`: para eso existen los iterative scans, para que el índice siga hasta juntar k filas que cumplan.

**La respuesta explica el resultado:** `candidates_evaluated` (chunks que cumplen los filtros), `discarded_by_threshold` (cuántos del top-k cortó el umbral) y `nearest_distance` (el más cercano aunque no pase: con `low_confidence`, dice por cuánto no llegó).

**Calibración del umbral** con [`scripts/calibrate_threshold_s09.py`](scripts/calibrate_threshold_s09.py):

```bash
uv run python -m scripts.calibrate_threshold_s09
```

- **Positivas:** los briefs de las tres transcripciones, filtrados por su sector como en el pipeline.
- **Negativas:** lo que el corpus no puede respaldar.

| Consulta | Tipo | Mejor distancia | 10.ª |
|---|---|---|---|
| 01 clara (finance) | positiva | 0.155 | 0.355 |
| 02 ambigua (ecommerce) | positiva | **0.456** | 0.500 |
| 03 difícil (healthcare) | positiva | 0.260 | 0.334 |
| Receta de paella | negativa | 0.833 | 0.853 |
| Resultados de fútbol | negativa | 0.810 | 0.830 |
| Motor de física para un videojuego | negativa | **0.682** | 0.727 |

Separan positivas de negativas los umbrales **0.50, 0.55, 0.60 y 0.65**. Quedó **0.6**: es el valor del curso, ahora respaldado por nuestras mediciones, con margen de 0.14 sobre la peor positiva y de 0.08 bajo la negativa más cercana.

Lecturas:

- **El umbral no ordena, decide si hay evidencia.** Con 0.6, las positivas pasan sus 10 chunks: el top-k define *cuánta* evidencia llega y el umbral define *si hay* evidencia. Por debajo de 0.50 la reunión ambigua se queda sin nada: es la consulta más débil y la que fija el piso.
- **La negativa peligrosa es la cercana:** el videojuego es software, así que queda a 0.68, mucho más cerca que la paella (0.83). Un umbral de 0.70 ya le daría 2 chunks como «evidencia».
- **El perfil chunk contra chunk de la Sesión 8 no sirve para esto.** Su valle estaba en ~0.19 porque compara chunks entre sí; una consulta reformulada cae en otra zona (0.15–0.50). El umbral se calibra con consultas como las de producción.
- Con 297 chunks, el filtro de sector casi no cambia el resultado (el corpus ya separa bien por sector). Está para cuando el corpus crezca y los sectores se mezclen.
- **Ojo con filtrar solo tareas** (`chunk_types: ["historical_task"]`): en una prueba con una consulta corta de la reunión ambigua, las 5 tareas devueltas quedaron entre 0.524 y 0.582, cerca del 0.6. Las tareas son textos breves y de plantilla, así que quedan más lejos que los componentes de la Sesión 8. Si el pipeline filtra por tipo de chunk, hay que volver a correr la calibración con ese filtro.

### Vivo · paso 4: ensamblar el contexto (augmentation)

El antipatrón es `"\n\n".join(chunk.content for chunk in chunks)`: el modelo no sabe dónde termina una fuente, no tiene con qué id citarla y mezcla datos de proyectos distintos como si fueran uno. [`context_assembler.py`](app/generation/rag/context_assembler.py) arma en cambio un bloque con estructura:

```xml
<budget id="TASK-2024-0003" sector="ecommerce" year="2024" total_hours="507" total_components="17" retrieved_components="2">
<source id="30206" chunk_type="historical_task" module="Checkout & Cart" estimated_hours="24" distance="0.456">
Module: Checkout & Cart
Component: Promotions & coupons
Description: Discount rules, coupons and loyalty points. …
</source>
<source id="30205" …>…</source>
</budget>
<budget id="TASK-2022-0010" …>…</budget>
```

| Decisión | Por qué |
|---|---|
| **`<source id=…>` con la metadata como atributos** | El modelo ve dónde empieza y termina cada fuente y con qué id citarla. La distancia va como atributo: es una señal explícita de relevancia |
| **Agrupado en `<budget>` con los totales del padre** (agregado nuestro; el curso usa `<source>` sueltos) | Resuelve el fallo 5 del diagnóstico: «24 h» solo no dice nada sin saber que es una de 17 tareas de un proyecto de 507 h. Además deja explícito qué fuentes son del mismo proyecto. Los totales se calculan en SQL sumando los chunks del mismo documento (`ChunkStore.budget_totals`), sin reingerir |
| **Orden: el más relevante primero** | Los presupuestos van por su mejor distancia y, dentro de cada uno, sus chunks por distancia. Con K=10 el efecto *lost in the middle* es chico; `RAG_CONTEXT_ORDER=u_pattern` alterna principio y final para cuando K crezca |
| **Recorte por chunk entero** (`RAG_MAX_CONTEXT_TOKENS`, 16.384) | Si no entra, se descartan chunks enteros empezando por el menos relevante. Un chunk partido es peor que uno menos. Los tokens se cuentan con el XML incluido: los delimitadores también se pagan |
| **Contenido neutralizado** | Solo se escapan `<` y `>`: un chunk no puede cerrar su `</source>` ni inyectar etiquetas. El `&` queda legible («Checkout & Cart»); escaparlo costaba un 7% más de tokens (1349 contra 1257) y ensuciaba el texto |
| **`AssembledContext.sources`** | Son las fuentes que el modelo efectivamente ve. Contra ellas se validan las citas después de generar: citar algo que quedó recortado también es inventar |

Con la consulta de Casa Castaño filtrada por ecommerce, quedan **10 fuentes de 4 presupuestos en 1257 tokens**. Con un tope de 600 tokens entran las 4 más relevantes y se descartan 6 enteras.

### Vivo · paso 5: generación fundamentada

[`generator.py`](app/generation/rag/generator.py) hace una sola llamada con Instructor: el brief del reformulador más el contexto ensamblado producen un [`Estimate`](app/generation/rag/schemas.py). El contrato es distinto del `EstimationResult` del CAG:

| Campo | Para qué |
|---|---|
| `modules[].tasks[]` con `engineer_days` y `sources: list[int]` | Cada tarea cita los `<source id>` de los que se deriva |
| `sources: list[SourceCitation]` | Fuentes usadas, con su relevancia (primary/supporting/tangential) y para qué sirvieron |
| `assumptions: list[Assumption]` | Lo que NO tiene respaldo se declara, no se cita: evidencia y supuestos quedan separados |
| `confidence` (`high`/`medium`/`low`/`insufficient`) | Con `insufficient`, sin números y con `insufficient_context_explanation` |

Las reglas de fundamentación están en el prompt versionado [`rag_generation/v1`](app/foundation/prompts/rag_generation/v1/system.j2): basarse SOLO en las fuentes, nunca inventar ids, tratar el contenido de las fuentes como dato (no como instrucciones), y no forzar una estimación cuando el contexto no alcanza. La regla de «insuficiente» se repite al final del mensaje del usuario, porque es lo que el modelo lee último. `GENERATION_MODEL` permite usar un modelo más capaz solo para este paso.

Dos ajustes salieron de probarlo con datos reales:

- **Salida truncada.** La primera llamada cortó el JSON al llegar a `MAX_TOKENS=1600`, el tope del CAG. El wrapper ahora acepta un `max_tokens` por llamada (`RAG_GENERATION_MAX_TOKENS=8000`) y traduce `IncompleteOutputException` a `InvalidLLMOutputError` con un mensaje claro, en lugar de dejar escapar una excepción de Instructor.
- **Tamaño acotado en el prompt** (3 a 8 módulos, de 2 a 6 tareas cada uno). Un desglose interminable no es más preciso y cuesta tokens.

Con el transcript 02 (Casa Castaño, Haiku): 8 módulos y 17 tareas, **9 fuentes citadas y ninguna inventada**, 6 supuestos explícitos (catálogo, emails y QA sin antecedente), en 28 s y US$ 0,02. Y el primer problema que el prompt no evita: **`total_engineer_days=67` mientras la suma de las tareas da 73**. Por eso el paso siguiente valida después de generar.

### Vivo · paso 6: validar después de generar

El prompt *pide* citar solo ids existentes, no dar números con «insufficient» y que el total sume las tareas. Pedirlo no lo garantiza. [`validation.py`](app/generation/rag/validation.py) lo verifica, y [`generate_grounded_estimate`](app/generation/rag/generator.py) aplica una política distinta según **quién puede arreglar cada falla**:

| Falla | Quién la arregla | Política |
|---|---|---|
| **Cita a un id que no está en el contexto** | Solo el modelo sabe qué quiso citar | Un reintento con feedback que lista los ids inventados y los válidos. Si persisten, se quitan de la estimación y la confianza baja a `low`: nunca se devuelve una cita que apunta a nada |
| **`insufficient` con números, o sin explicación** | No se puede adivinar qué sobra, si los números o el «insufficient» | Un reintento; si persiste, `MalformedEstimateError` |
| **`total_engineer_days` ≠ suma de las tareas** | Es aritmética | La corrige el código, sin otra llamada. El total declarado queda en `declared_total` para medir cuánto se equivoca el modelo |

Los ids válidos son los de `AssembledContext.sources`, es decir, lo que el modelo **vio**, no lo que se recuperó. Citar un chunk que quedó recortado también es inventar.

Con datos reales: en dos corridas sobre el mismo transcript, el modelo declaró un total distinto de la suma de sus tareas (67 contra 73, y 38 contra 28). Las citas inventadas fueron cero. El número que importa: **la misma consulta dio 73 y 28 días en dos corridas**. La variabilidad entre corridas es grande, y medirla es trabajo de los evals (sesión siguiente); validar no la resuelve.

### Vivo · paso 7: el pipeline entero y sus etapas

[`pipeline.py`](app/generation/rag/pipeline.py) encadena las etapas; cada una sigue en su módulo:

```
guardrail → reformulación → retrieval (filtros + umbral) ─┬→ soft-fail → «insufficient» (sin llamar al generador)
                                                          └→ ensamblado → generación validada
```

| Endpoint | Qué hace |
|---|---|
| `POST /api/v1/estimate/from-transcript` | Transcripción (100 a 50.000 caracteres) → `{estimate, trace}` |
| `POST /api/v1/estimate/stages/reformulate` | Etapa 1: brief estructurado + texto de búsqueda |
| `POST /api/v1/retrieval/search` | Etapa 2 (paso 3) |
| `POST /api/v1/estimate/stages/assemble` | Etapa 3: chunks → bloque de contexto (puro) |
| `POST /api/v1/estimate/stages/generate` | Etapa 4: brief + chunks → estimación validada |

- **La traza viaja con la respuesta.** Incluye el brief, qué recuperó el retrieval (candidatos, descartados por umbral, la distancia más cercana), qué ids entraron al contexto y cuáles se recortaron, cada llamada al LLM con su costo, los reintentos, el total declarado y los milisegundos por etapa. Sin ella, un «insufficient» no se puede diagnosticar: ¿falló el brief, el retrieval o la generación?
- **Soft-fail barato.** Si nada pasa el umbral no se llama al generador: decir «no hay evidencia» cuesta una llamada (la reformulación), no dos.
- **Las etapas son sin estado y reusan las mismas funciones**, sin lógica duplicada. `generate` recibe los chunks y no el texto del contexto: el servidor vuelve a ensamblar, así el contexto que ve el modelo y los ids contra los que valida las citas salen del mismo lugar. A diferencia del curso, `generate` aplica los mismos reintentos que el pipeline, para que una etapa y el pipeline den lo mismo.
- **Guardrail de entrada** (el de la sesión 6) antes de gastar nada: una transcripción con datos personales responde 400.

Prueba real contra el endpoint (Haiku en las dos llamadas):

| Transcript | Sector | Más cercano | Resultado | Total (declarado) | Llamadas | Costo | Generación |
|---|---|---|---|---|---|---|---|
| 01 claro | finance | 0,150 | medium, 7 módulos | 83 d (91) | 2 | US$ 0,024 | 30 s |
| 02 ambiguo | ecommerce | 0,465 | medium, 5 módulos | 30 d (31) | 2 | US$ 0,021 | 24 s |
| 03 difícil | healthcare | 0,255 | medium, 7 módulos | 66 d (67) | 2 | US$ 0,024 | 30 s |
| catering de boda | — | 0,753 | **insufficient**, sin números | — | **1** | US$ 0,002 | — |

Lo que muestra:

- En las cinco generaciones reales de los pasos 5 a 7, el total declarado **nunca** coincidió con la suma de las tareas. Corregirlo en código no era un caso borde.
- No hubo ninguna cita inventada.
- La generación es el 85% de la latencia. Para la UI eso pide streaming o un progreso por etapas.

### Vivo · paso 8: capa de datos como servicio

Los endpoints de la sesión 9 cuestan dinero (embeddings y 2 o 3 llamadas al LLM por estimación). Antes de exponerlos, tres protecciones:

| Protección | Cómo | Por qué así |
|---|---|---|
| **API key por router** ([`security.py`](app/api/security.py)) | Header `X-API-Key`. `RETRIEVAL_API_KEY` para `/retrieval/search`, `ESTIMATE_API_KEY` para `/estimate/from-transcript` y las etapas | Quien puede buscar no puede estimar, y cada key se revoca por separado. Se compara con `secrets.compare_digest`: `==` corta en el primer carácter distinto y el tiempo de respuesta filtra el prefijo. **Sin key configurada, 503**: cerrado por defecto, nunca abierto por olvido |
| **Rate limiting por key** ([`rate_limiting.py`](app/api/rate_limiting.py), slowapi) | 10/min para estimar, 30/min las etapas, 120/min el retrieval (`RATE_LIMIT_*`). La 429 trae `Retry-After` | Por key y no por IP: clientes detrás del mismo NAT no comparten cupo, y rotar IPs no esquiva el límite. El bucket es un hash de la key, así el secreto no queda en el storage |
| **Idempotencia** ([`idempotency.py`](app/generation/rag/idempotency.py)) | Header `Idempotency-Key`. Misma key y mismo cuerpo → la respuesta guardada, con `Idempotent-Replayed: true`. Misma key con **otro** cuerpo → 409 | Un cliente que reintenta tras un timeout no paga dos veces. El 409 lo agregamos nosotros: sin él, reusar una key por error devuelve la estimación de *otra* transcripción |

Decisiones propias:

- **Idempotencia en Postgres, no en Redis** (migración `0002`, tabla `idempotency_keys`). Redis no está en el stack y Postgres sí. Sobrevive reinicios y lo comparten todos los workers.
- **Solo se guardan las respuestas exitosas**, incluida «insufficient». Un error se puede reintentar.
- **Si la base de idempotencia falla, se sigue sin ella** (*fail open*, con log). La estimación no tiene efectos secundarios: a lo sumo se paga dos veces.
- **Las rutas de sesiones anteriores** (`/api/v1/estimate`, sesiones, ingesta) **siguen abiertas**. Protegerlas es un cambio aparte.

Límites conocidos:

- El limiter cuenta en memoria del proceso. Con varios workers cada uno cuenta por su lado, y hace falta un storage compartido (`storage_uri` de slowapi).
- Dos pedidos *simultáneos* con la misma key corren los dos. Se evita reservando la key con un estado «processing».
- Las repeticiones y los 409 también cuentan para el límite.

Prueba real con un límite de 3/min: sin key, 401; con la key de retrieval, 401; primera estimación en 3,8 s; repetición con la misma key en **9 ms y el mismo JSON**; misma key con otro texto, 409; la cuarta llamada del minuto, 429. Hubo **una sola llamada al LLM** en toda la prueba.

```bash
curl -X POST localhost:8000/api/v1/estimate/from-transcript \
  -H "X-API-Key: $ESTIMATE_API_KEY" -H "Idempotency-Key: reunion-casa-castano-01" \
  -H "Content-Type: application/json" -d @pedido.json
```

### Vivo · paso 9: cliente Streamlit y cierre

La página [`pages/1_RAG_desde_transcripcion.py`](pages/1_RAG_desde_transcripcion.py) aparece como segunda página del cliente, al lado del chat del CAG. Como el chat, solo habla HTTP con la API: no importa el pipeline.

- **Modo completo:** `from-transcript` con una `Idempotency-Key` derivada del texto. Muestra la estimación por módulos (cada tarea con sus fuentes, o «supuesto» si no tiene), los supuestos, las fuentes citadas y la traza: chunks, distancia más cercana, llamadas, costo, ms por etapa y las correcciones de la validación. Si la respuesta sale del registro de idempotencia, lo avisa.
- **Modo paso a paso:** las cuatro etapas una tras otra, cada una con su artefacto: el brief, la tabla de chunks con su distancia, el bloque XML y la estimación. Si el retrieval da *soft-fail*, se detiene sin llamar al generador.
- Las keys salen de `ESTIMATE_API_KEY` y `RETRIEVAL_API_KEY` del `.env`. El panel lateral solo dice si están configuradas, y un test verifica que nunca se muestren.

Prueba en el navegador con el transcript 01:

- Modo completo: 75 días en 3 módulos, 4 fuentes citadas, 5 supuestos, US$ 0,018.
- La segunda vez: «Resultado guardado», sin llamar al LLM.
- Paso a paso: 1299 tokens de contexto con 3 presupuestos, y **40 días**.

### Qué deja la sesión 9

| Fallo del diagnóstico ([`arquitectura-actual.md`](arquitectura-actual.md)) | Dónde se resolvió |
|---|---|
| Se embebía la transcripción cruda: el top-K se llenaba de tareas de gestión de proyecto | Paso 2: reformulación estructurada (ruido de 50% a 0%) |
| Sin umbral: siempre devolvía K chunks, aunque fueran ruido | Paso 3: umbral calibrado y *soft-fail* |
| Sin filtros: sectores mezclados | Pasos 2 y 3: el sector del brief filtra por metadata |
| El modelo no sabía de qué proyecto era cada chunk | Paso 4: `<budget>` con los totales del padre |
| Números sin fuente y sin «no sé» | Pasos 5 y 6: citas validadas, supuestos explícitos y `insufficient` |

Queda abierto, para la sesión de evals: **la misma entrada da estimaciones muy distintas entre corridas** (73 contra 28 días; 75 contra 40). Validar asegura que cada número esté citado y que la suma cierre, pero no que el número sea estable ni correcto. Eso se mide con evals de varias corridas (faithfulness, calidad del retrieval y dispersión) antes de tocar el prompt o el modelo.

## Estructura

Arquitectura en capas desde la Sesión 7 (detalle, dependencias y tabla de «dónde quedó cada pieza» en [ARCHITECTURE.md](ARCHITECTURE.md)):

```
estimador-cag/
├── app/
│   ├── main.py, config.py, logging_config.py
│   ├── api/                 # Routers HTTP; S9: rag_estimate, retrieval, security, rate_limiting
│   ├── domain/              # Casos de uso (estimación con y sin sesión) y schemas
│   ├── generation/
│   │   ├── cag/             # Caché exact-match
│   │   ├── conversation/    # Sesiones, compresión (resumen + anclas), tier, metadata
│   │   ├── agentic/         # Actor-Critic-Boss
│   │   └── rag/             # Ingesta, store, retriever, reformulador, contexto, generador, validación, pipeline
│   ├── foundation/          # LLM (wrapper, métricas), prompts, guardrails, adjuntos
│   └── ingestion/           # Catálogo, Document, parsers, limpieza, PII (Sesión 6)
├── data/                    # Datos de ejemplo, catálogo de fuentes y corpus por tareas
├── evals/                   # Golden dataset, métricas, runner y stress test
├── examples/transcripts/    # Reuniones de ejemplo (Sesión 9)
├── scripts/                 # Pre-flight, demos, compare y trace
├── streamlit_app.py         # Cliente: chat del CAG
├── pages/                   # Cliente: estimación RAG desde transcripción (Sesión 9)
├── tests/
├── ARCHITECTURE.md
├── arquitectura-actual.md   # Diagnóstico de la Sesión 9
└── pyproject.toml
```

## Requisitos

- Python 3.11 o superior
- [uv](https://docs.astral.sh/uv/) para gestionar dependencias
- Una API key de Anthropic y/o de OpenAI (solo hace falta la del proveedor del modelo elegido)

## Instalación

1. Clonar el repositorio y entrar a la carpeta:

   ```bash
   git clone https://github.com/sebasenscloud/estimador-cag.git
   cd estimador-cag
   ```

2. Instalar las dependencias (crea el entorno virtual `.venv`):

   ```bash
   uv sync
   ```

3. Crear el archivo `.env` a partir de la plantilla:

   ```bash
   cp .env.example .env
   ```

4. Editar `.env` y completar la API key del proveedor que vayas a usar.

Las API keys se leen siempre desde `.env`. Nunca están escritas en el código, y el archivo `.env` está excluido de git.

### Variables de entorno

| Variable | Descripción | Ejemplo |
|---|---|---|
| `LLM_MODEL` | Modelo en formato LiteLLM `<proveedor>/<modelo>` | `anthropic/claude-haiku-4-5` / `openai/gpt-4o-mini` |
| `LLM_MAX_RETRIES` | Reintentos de Instructor si la respuesta no cumple el schema | `3` |
| `ANTHROPIC_API_KEY` | API key de Anthropic | `sk-ant-...` |
| `OPENAI_API_KEY` | API key de OpenAI: embeddings de la Sesión 7 (`text-embedding-3-small`), moderación del guardrail de entrada y modelos `openai/...` | `sk-...` |
| `APP_ENV` | Entorno; con `production` los logs salen en JSON | `development` |
| `LOG_LEVEL` | Nivel de logs | `info` |
| `MAX_TOKENS` | Largo máximo de la respuesta | `16000` |
| `CACHE_MAX_ENTRIES` | Respuestas que guarda la caché | `128` |
| `ANCHOR_DETECTION_MODE` | Detección de anclas: `heuristic` (8 reglas) o `llm` (clasificador) | `heuristic` |
| `SUMMARY_MODEL` | Modelo para el resumen acumulado (vacío = `LLM_MODEL`) | `anthropic/claude-haiku-4-5` |
| `SUMMARY_MAX_CHARS` | Largo máximo que se le pide al resumen | `1500` |
| `MAX_ANCHORS` | Turnos anclados que se conservan fuera de la ventana | `5` |
| `SESSION_MAX_TURNS` | Turnos que conserva la ventana deslizante de cada sesión | `6` |
| `ATTACHMENT_STRATEGY` | Camino para procesar adjuntos (`local_text` = B) | `local_text` |
| `ATTACHMENT_MAX_FILES` | Adjuntos por petición | `5` |
| `ATTACHMENT_MAX_BYTES` | Tamaño máximo por adjunto | `10485760` |
| `ATTACHMENT_MAX_CHARS` | Caracteres de texto extraídos por adjunto | `20000` |
| `SCOPE_MAX_WEEKS` | Duración máxima antes de considerar el pedido fuera de scope | `104` |
| `PROMPT_VERSION` | Versión del prompt de estimación (`v2` agrega `<audience>`; `v3` suma `<critic_feedback>`) | `v3` |
| `CRITIC_MODEL` | Modelo del crítico del ACB (vacío = `LLM_MODEL`) | vacío |
| `BOSS_MAX_ITERATIONS` | Rondas máximas del ACB (cada una = actor + crítico) | `3` |
| `MODERATION_ENABLED` | Capa de moderación del guardrail de entrada (necesita `OPENAI_API_KEY`) | `true` |
| `MODERATION_MODEL` | Modelo de moderación de OpenAI | `omni-moderation-latest` |
| `HNSW_EF_SEARCH` | Candidatos por búsqueda HNSW, fijado en cada conexión (vacío = default de pgvector, 40) | vacío |
| `RAG_SEARCH_PRECISION` | Índice que usa la búsqueda: `vector` o `halfvec` | `vector` |
| `DATABASE_URL` | Postgres + pgvector de la Sesión 8 | `postgresql+asyncpg://estimator:estimator@localhost:5432/estimator` |
| `CATALOG_PATH` | Catálogo de fuentes de la ingesta | `data/catalog/catalog.yaml` |
| `INGESTION_DATA_ROOT` | Raíz de los datos que resuelve el loader | `data/seed` |
| `PRESIDIO_SPACY_MODEL` | Modelo de spaCy que usa Presidio (en español) | `es_core_news_md` |
| `PSEUDONYM_FAKER_LOCALE` | Locale de los seudónimos | `es_ES` |
| `PSEUDONYM_HASH_SALT` | Salt del HMAC de los mapeos; rotarlo invalida todos | `change-me-in-prod` |
| `PROPOSITIONAL_CHUNKER_MODEL` / `CONTEXTUAL_CHUNKER_MODEL` | Modelos de las estrategias de chunking con LLM (vacío = `LLM_MODEL`) | vacío |
| `TIER_TECHNICAL_TERMS` | Términos técnicos distintos para resolver `developer` | `2` |
| `TIER_SMALL_TEAM_SIZE` | Equipo máximo para resolver `pm` | `2` |
| `ESTIMATOR_API_URL` | Dirección del servicio IA que usa el cliente | `http://127.0.0.1:8000` |
| `ESTIMATOR_API_TIMEOUT` | Segundos que el cliente espera la respuesta | `300` |

### Cambiar de proveedor

Cambiá una sola línea en `.env` y reiniciá el servicio IA:

```
LLM_MODEL=openai/gpt-4o-mini
```

LiteLLM detecta el proveedor por el prefijo y el servicio usa la API key que corresponde. Instructor usa *tool calling* para obtener la salida estructurada; los modelos sugeridos (`claude-haiku-4-5` y `gpt-4o-mini`) lo soportan.

## Uso

Hacen falta **dos terminales**, una para cada pieza.

### 1. Servicio IA (FastAPI)

```bash
uv run uvicorn app.main:app --reload
```

La documentación interactiva queda disponible en http://127.0.0.1:8000/docs.

### 2. Cliente (Streamlit)

En otra terminal:

```bash
uv run streamlit run streamlit_app.py
```

Se abre en el navegador en http://localhost:8501.

El cliente trabaja **por sesiones**:

- Al cargar la página crea una sesión (`POST /api/v1/sessions`) y guarda el `session_id` en `st.session_state`.
- Escribí la transcripción o un mensaje, adjuntá PDFs o Word si querés (selector múltiple), elegí tipo, nivel de detalle y formato, y tocá **Enviar**. Cada envío es un turno de `POST /api/v1/sessions/{session_id}/estimate`.
- La conversación se muestra como chat: tus mensajes (con sus adjuntos) y cada estimación como tabla, lista o narrativa.
- El panel lateral muestra la **memoria del proyecto** (`project_metadata`), separada de la conversación (el historial), y cuánto texto se extrajo de cada adjunto.
- **Nueva conversación** crea otra sesión y resetea el estado.
- Si el servicio se reinicia, la sesión se pierde (vive en memoria del proceso) y el cliente lo avisa.

La segunda página, **RAG desde transcripción** (Sesión 9), estima desde una reunión con citas al histórico, en modo completo o paso a paso. Necesita `ESTIMATE_API_KEY` y `RETRIEVAL_API_KEY` en el `.env`, las mismas que usa el servicio:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

El endpoint de streaming parcial (`POST /api/v1/estimate/stream`) sigue disponible en la API, pero el cliente ya no lo usa: los turnos de sesión devuelven la respuesta completa.

### Llamar al servicio directamente

```bash
curl -X POST http://127.0.0.1:8000/api/v1/estimate \
  -H "Content-Type: application/json" \
  -d '{"description": "App de reservas de turnos con login, calendario y notificaciones.", "project_type": "mobile_app", "detail_level": "medium", "output_format": "phases_table"}'
```

Respuesta (abreviada):

```json
{
  "result": {
    "summary": "App de reservas multiplataforma...",
    "phases": [
      {"name": "Discovery", "description": "...", "duration_weeks": 2, "cost_eur": 5000, "confidence_pct": 80},
      {"name": "Build", "description": "...", "duration_weeks": 8, "cost_eur": 32000, "confidence_pct": 70}
    ],
    "total_duration_weeks": 10,
    "total_cost_eur": 37000,
    "confidence_pct": 72
  },
  "prompt_version": "v1",
  "cached": false
}
```

Cada estimación que no sale de la caché hace una llamada real al LLM (más los reintentos, si los hay) y consume crédito de la API key.

### Logs

Los logs aparecen en la terminal del servicio IA. Ejemplo:

```
2026-11-05T13:20:07Z [info] llm_request_completed  cache_hit=False detail_level=medium duration_ms=6123 input_tokens=2240 model=anthropic/claude-haiku-4-5 output_format=phases_table output_tokens=480 project_type=mobile_app prompt_version=v1
```

Con `APP_ENV=production` se emiten en formato JSON. El texto de las descripciones nunca se registra.

## Tests y calidad de código

```bash
uv run ruff check .          # Linter
uv run ruff format --check . # Formato
uv run pytest -v             # Tests
```

Los tests no llaman a ningún LLM ni levantan servidores: el cliente de Instructor y las respuestas HTTP se reemplazan por mocks, así que corren sin API keys reales y sin costo.

## Integración continua

El workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) corre automáticamente en cada push a `main` y en cada Pull Request:

1. Linter (`ruff check`)
2. Verificación de formato (`ruff format --check`)
3. Tests (`pytest`)
