# Playbook de AI Engineering: de un prompt a un sistema en producción

Este documento convierte lo que hicimos en el **estimador de presupuestos** (curso de AI Engineering de LIDR) en **pasos reutilizables para cualquier proyecto con LLM**. Para cada fase:

- **Objetivo:** qué problema resuelve.
- **Pasos:** qué hacer, en orden.
- **Decisiones de arquitectura:** qué hay que decidir y documentar.
- **Listo cuando:** la checklist para saber si la fase está completa.
- **En el estimador:** dónde está aplicado, como ejemplo concreto.

Se actualiza al cerrar cada sesión del curso. Sirve como guía para el proyecto final: si todas las casillas de una fase están marcadas, esa parte técnica y de arquitectura está cubierta.

**Dos formas de usarlo:**

- **Proyecto nuevo:** copiá este archivo, borrá las líneas «En el estimador» y andá marcando las casillas a medida que avanzás.
- **Proyecto que ya existe:** usalo como auditoría, con el procedimiento de la sección [Validar un proyecto existente](#validar-un-proyecto-existente-auditoría). Para cada punto se busca **evidencia** en el código, se clasifica y se priorizan las brechas.

Si una fase no aplica (por ejemplo, tu sistema no necesita RAG), dejá escrito **por qué**: esa decisión también es parte del trabajo.

---

## Principios transversales (aplican a todas las fases)

- [ ] **Medir antes de optimizar.** Toda optimización arranca con una línea de base con números (latencia, costo, calidad) y termina con la misma medición, sobre la misma muestra.
- [ ] **Una decisión, un registro.** Cada decisión de arquitectura queda escrita con las alternativas, los números y el porqué (en el README o en un ADR).
- [ ] **Configuración, no código.** Lo que cambia entre entornos o se ajusta midiendo (modelo, versión de prompt, umbrales, `ef_search`) vive en variables de entorno tipadas, no en constantes.
- [ ] **Tests sin servicios pagos.** Los tests nunca llaman a un LLM, a la API de embeddings ni a la de moderación reales: se reemplazan por dobles y hay una guarda que lo impide.
- [ ] **Observabilidad desde el día uno.** Logs estructurados de cada llamada al modelo y de cada request, con tokens, costo, latencia y errores.
- [ ] **Seguridad por defecto.** Los secretos nunca van al repo, la PII se trata explícitamente y la entrada del usuario se valida antes de llegar al modelo.
- [ ] **Pasos chicos y verificables.** Un commit por paso, con lint y tests en verde, y CI que lo comprueba.
- [ ] **Comparar contra la verdad.** Lo aproximado (un índice, un caché, un resumen) se mide contra lo exacto (búsqueda exacta, la respuesta sin caché, el historial completo).
- [ ] **Medir por segmento.** Un promedio puede esconder que un grupo minoritario está mal: medir también cada segmento que importa.
- [ ] **Lo que el código puede arreglar, no se le pide al modelo.** La aritmética, los formatos o los ids válidos se verifican (y se corrigen) en código. Al modelo se le pide un reintento solo para lo que únicamente él sabe resolver.
- [ ] **Una corrida no es una medición.** Con temperatura y modelos no deterministas, la misma entrada da salidas distintas. Toda conclusión sobre calidad sale de varias corridas (evals), no de un ejemplo.

---

## Fase 0 · Fundaciones del servicio

**Objetivo:** un servicio LLM mínimo, observable y fácil de cambiar, antes de agregar inteligencia.

**Pasos**
1. Scaffolding en capas: API, dominio (contratos), casos de uso, infraestructura (proveedores, persistencia). Las dependencias van de arriba hacia abajo.
2. Configuración tipada con variables de entorno (`pydantic-settings`) y `.env.example` documentado.
3. Wrapper de proveedores LLM (una interfaz para todos: cambiar de modelo es una línea de configuración).
4. Logs estructurados (`structlog`) de cada llamada y cada request.
5. Caché exact-match para solicitudes idénticas, con la clave bien definida (modelo + versión de prompt + entrada).
6. Cliente o interfaz (Streamlit) con streaming y métricas visibles (tokens, costo, latencia).
7. CI con linter y tests en cada push.

**Decisiones de arquitectura**
- [ ] Separación en capas y regla de dependencias.
- [ ] Proveedor y modelo por defecto, y cómo se cambia.
- [ ] Qué entra en la clave del caché (y qué la invalida).

**Listo cuando**
- [ ] Un endpoint de punta a punta responde, con tests.
- [ ] Cambiar de proveedor no toca código.
- [ ] Cada llamada al modelo deja un log con tokens, costo y duración.
- [ ] CI en verde.

**En el estimador:** sesiones 1 a 3. `ARCHITECTURE.md`, wrapper LiteLLM, caché LRU exact-match, `structlog`, interfaz Streamlit con streaming y métricas en la barra lateral, CI con ruff y pytest.

---

## Fase 1 · Contrato y salida estructurada

**Objetivo:** que el modelo devuelva datos que el sistema pueda usar, no texto libre.

**Pasos**
1. Definir el contrato con esquemas tipados (Pydantic): request, response y el resultado del modelo, con enums y validaciones.
2. Prompts versionados en plantillas (Jinja2), con la versión activa elegida por configuración.
3. Salida estructurada (Instructor): el modelo devuelve JSON que cumple el esquema; si no lo cumple, se reintenta con el error.
4. Guardrails de salida con **políticas declaradas** para cada falla: *fix* (corregir en código, por ejemplo totales), *retry* (reintentar), *filter* (respuesta degradada).
5. Streaming parcial del objeto estructurado para la interfaz.

**Decisiones de arquitectura**
- [ ] Qué calcula el modelo y qué calcula el código (lo aritmético o lo determinista va en código).
- [ ] Política ante cada tipo de falla de validación.
- [ ] Esquema de versionado de prompts.

**Listo cuando**
- [ ] Ninguna respuesta del modelo llega al cliente sin validar contra el esquema.
- [ ] Cada falla de validación tiene una política y un test.
- [ ] Cambiar de versión de prompt es configuración.

**En el estimador:** sesión 4. `EstimationResult`, prompts `.j2`, Instructor + LiteLLM, pipeline con políticas fix/retry/filter, `POST /api/v1/estimate/stream`.

---

## Fase 2 · Estado y contexto conversacional

**Objetivo:** conversaciones de varios turnos sin perder los datos importantes ni explotar el contexto.

**Pasos**
1. Modelo de sesión: historial más **estado estructurado** del dominio (por ejemplo, `project_metadata`).
2. Extracción del estado desde la conversación (extractor LLM) y su inyección en el system prompt.
3. Gestión del historial: ventana deslizante, **anclas** (turnos críticos que nunca salen), compresión híbrida (resumen + anclas + ventana).
4. Auditabilidad: de qué turno salió cada dato del estado.
5. Adaptar la salida a la audiencia (tier dinámico), con posibilidad de override humano.
6. Adjuntos y multimodal: un router que decide, por documento, el camino (texto extraído o bloque nativo para el modelo).
7. Endpoint de debug para inspeccionar el estado de una sesión.

**Decisiones de arquitectura**
- [ ] Qué se guarda como estado estructurado y qué queda en el historial.
- [ ] Estrategia de compresión y qué se ancla.
- [ ] Cómo se procesa cada tipo de adjunto.

**Listo cuando**
- [ ] Un dato dicho en el turno 1 («presupuesto tope 50k») sigue presente en el turno 30.
- [ ] El tamaño del contexto está acotado y medido.
- [ ] Cada dato del estado tiene su origen.
- [ ] Tests de integración de sesiones de varios turnos.

**En el estimador:** sesión 5. Sesiones, `project_metadata` con origen de cada hecho, anclas, compresión híbrida, tier dinámico, adjuntos con router por documento, `GET /api/v1/sessions/{session_id}`.

---

## Fase 3 · Calidad y seguridad (evals y guardrails)

**Objetivo:** saber con números si el sistema responde bien y protegerlo de entradas maliciosas.

**Pasos**
1. Golden dataset: casos representativos con lo esperado, corridos como una suite.
2. Métricas binarias y deterministas cuando se pueda (contiene / no contiene, cumple / no cumple), antes que un juez LLM.
3. Runner de evals que se pueda correr después de cada cambio de prompt o de modelo.
4. Guardrail de entrada: moderación, detección de prompt injection y PII.
5. Patrones de autocrítica cuando haga falta (Actor-Critic-Boss: auditar en vez de inventar).
6. Observabilidad del wrapper: métricas y costo por llamada.

**Decisiones de arquitectura**
- [ ] Qué métricas definen «bien» para tu dominio.
- [ ] Qué se bloquea, qué se enmascara y qué se deja pasar en la entrada.
- [ ] Umbral de calidad mínimo para desplegar un cambio.

**Listo cuando**
- [ ] Hay una corrida de evals registrada con sus números, y se repite ante cada cambio.
- [ ] Las entradas maliciosas conocidas están cubiertas por tests.
- [ ] Se conoce el costo por solicitud.

**En el estimador:** sesión 5. Golden dataset de 16 casos, tres métricas binarias, guardrail de moderación, injection y PII, Actor-Critic-Boss.

---

## Fase 4 · Datos: decidir la arquitectura de conocimiento y preparar el corpus

**Objetivo:** decidir con datos cómo le llega el conocimiento al modelo (CAG, RAG o híbrido) y tener un corpus limpio y defendible.

**Pasos**
1. **Stress test** de la opción simple (CAG: todo el conocimiento en el contexto): ¿hasta qué tamaño aguanta en costo, latencia y calidad?
2. Decisión CAG / RAG / híbrido, con los números del stress test.
3. Catálogo de fuentes: qué datos hay, de dónde vienen, con qué calidad, dueño y frecuencia de actualización.
4. Ingesta a un **documento canónico** común a todas las fuentes.
5. Limpieza y validación (esquema, duplicados, valores fuera de rango), con reporte de lo descartado.
6. PII y cumplimiento (GDPR): qué datos personales hay, cómo se anonimizan y la base legal.
7. Pre-flight: chequeo automático de que el stack está sano antes de construir.

**Decisiones de arquitectura**
- [ ] CAG, RAG o híbrido, con el umbral en el que conviene cambiar.
- [ ] Formato del documento canónico.
- [ ] Política de PII y de retención.

**Listo cuando**
- [ ] La decisión de arquitectura está justificada con mediciones propias.
- [ ] Cada fuente está catalogada y entra por el mismo formato.
- [ ] Hay reglas de validación con tests y un reporte de calidad del corpus.
- [ ] La PII está identificada y tratada.

**En el estimador:** sesión 6. `REPORT.md` del stress test, decisión arquitectónica, catálogo, `Document` canónico, limpieza, PII y GDPR.

---

## Fase 5 · Representación: chunking y embeddings

**Objetivo:** convertir el corpus en unidades buscables que conserven el significado.

**Pasos**
1. Embedder detrás de una interfaz (modelo y dimensión configurables) y medida de similitud (coseno).
2. Pipeline de embeddings por lotes, con conteo de tokens y costo.
3. **Comparar estrategias de chunking** (fijo, por estructura del documento, semántico) sobre consultas reales, y elegir con números.
4. Metadata en cada chunk (tipo, documento de origen, campos de filtro futuros).

**Decisiones de arquitectura**
- [ ] Modelo de embeddings y dimensión (costo, idioma, calidad).
- [ ] Estrategia de chunking y tamaño.
- [ ] Qué metadata lleva cada chunk (pensando en los filtros del retrieval).

**Listo cuando**
- [ ] La estrategia de chunking se eligió comparando al menos dos alternativas.
- [ ] Se conoce el costo de embeber el corpus completo.
- [ ] Los chunks llevan la metadata necesaria para filtrar.

**En el estimador:** sesión 7. Embedder de OpenAI (`text-embedding-3-small`, 1536), chunker estructural, comparación de estrategias.

---

## Fase 6 · Almacenamiento vectorial y búsqueda

**Objetivo:** persistir los vectores en una base operable y exponer la búsqueda semántica.

**Pasos**
1. Base vectorial (Postgres + pgvector) en contenedor, con healthcheck.
2. Migraciones versionadas (Alembic) para el esquema.
3. Esquema documento → chunks (FK con cascada, metadata JSONB, índices relacionales para filtros).
4. Ingesta persistente: transaccional e idempotente (detectar duplicados), con errores claros (409, 502, 503).
5. Endpoint de búsqueda semántica (distancia coseno) con un contrato tipado.
6. Script de consultas de ejemplo con salida versionada, para comparar cambios.

**Decisiones de arquitectura**
- [ ] Base vectorial (dedicada o Postgres) y por qué.
- [ ] Esquema y qué va en columnas o en metadata.
- [ ] Qué hacer ante una ingesta duplicada.

**Listo cuando**
- [ ] El esquema se crea solo con migraciones.
- [ ] Reingestar el mismo documento no duplica datos.
- [ ] Hay tests de integración contra la base real (que se saltean si no está).

**En el estimador:** sesión 8, ejercicio previo. `docker-compose.yml`, `alembic/`, `documents` + `chunks`, `POST /api/v1/embeddings/ingest`, `POST /api/v1/search`, `scripts/query_examples.py`.

---

## Fase 7 · Indexación, rendimiento y operación de la base vectorial

**Objetivo:** que la búsqueda escale y que se pueda operar en producción sin sorpresas.

**Pasos**
1. **Línea de base sin índice** con un corpus de tamaño realista (si hace falta, sintético con embeddings reales).
2. Ajustar la base para construir y consultar índices (memoria, workers, `random_page_cost` en SSD).
3. Crear el índice ANN (HNSW) con la operator class que coincide con el operador de las consultas. Verificar con `EXPLAIN` que se usa.
4. Barrer el parámetro de búsqueda (`ef_search`) midiendo **recall contra la búsqueda exacta** y latencia, y elegir el codo.
5. Verificar la **salud del grafo**: nodos inalcanzables y recall **por segmento**, no solo en promedio.
6. Evaluar compresión (`halfvec`): tamaño contra resultados.
7. Monitoreo: uso de cada índice (`idx_scan`), filas vivas y muertas, índices inválidos, tamaños.
8. Ciclo de mantenimiento: `ANALYZE` después de cargas, `VACUUM`, `REINDEX CONCURRENTLY` ante degradación.
9. Llevar los parámetros probados a configuración y documentar dónde vive cada uno.

**Decisiones de arquitectura**
- [ ] Tipo de índice y parámetros de construcción (`m`, `ef_construction`).
- [ ] `ef_search` adoptado, con el recall que se gana y la latencia que se paga.
- [ ] Precisión del vector (`vector` o `halfvec`).
- [ ] Cadencia de mantenimiento.

**Listo cuando**
- [ ] Hay números de antes y después del índice.
- [ ] El planificador usa el índice sin forzarlo.
- [ ] El recall está medido contra la búsqueda exacta, también por segmento.
- [ ] Las consultas de monitoreo y el ciclo de mantenimiento están en scripts y en el README.
- [ ] Los parámetros de búsqueda son configurables sin tocar código.

**En el estimador:** sesión 8 en vivo, bloques 1 a 5. `scripts/*_s08.py`, `scripts/sql_s08/01` a `06`, `HNSW_EF_SEARCH`, `RAG_SEARCH_PRECISION`. Hallazgos:
- el índice no se usaba por el TOAST, y se resolvió con `random_page_cost = 1.1`;
- 39 de 60 chunks reales eran inalcanzables, por los sintéticos casi duplicados.

Para medir todo esto en cualquier proyecto con pgvector existe la herramienta [pgvector-health](https://github.com/sebasenscloud/pgvector-health).

---

## Fase 8 · Comprensión de la consulta (query understanding)

**Objetivo:** que lo que se embebe se parezca al corpus. Un texto crudo del usuario (una transcripción, un mail) tiene saludos, logística y dudas que tapan la intención.

**Pasos**
1. **Diagnóstico con el texto crudo:** embeberlo tal cual y mirar qué recupera. Si el top-K se llena de ruido (en el estimador, tareas de «gestión de proyecto»), hace falta reformular.
2. **Extracción estructurada** con un esquema (función, funcionalidades, tecnologías, sector, escala, restricciones). Los campos con valores cerrados (sector) se validan contra los del corpus.
3. **Componer el texto de búsqueda** con los campos que describen *qué se construye*. Lo que no está en el corpus (país, plazos, logística) no se embebe: va al prompt de generación.
4. **Fallback** si la extracción falla (una reescritura en texto libre) y, si también falla, un error explícito.
5. **Comparar estrategias** (crudo, estructurado, HyDE) con la mejor distancia, el % de ruido en el top-K y el acierto del filtro.
6. Mapear los campos a los filtros de la fase siguiente (sector → filtro de metadata).

**Decisiones de arquitectura**
- [ ] Estrategia de reformulación, justificada con la comparación.
- [ ] Qué campos se embeben y cuáles van solo a la generación.
- [ ] Modelo de la reformulación (suele alcanzar uno barato).

**Listo cuando**
- [ ] Hay números del texto crudo contra el reformulado sobre las mismas consultas.
- [ ] El esquema tiene tests de cada campo y del fallback.
- [ ] El prompt de reformulación está versionado.

**En el estimador:** sesión 9, paso 2. `query_reformulator.py`, `prompts/query_reformulation/v1`, `scripts/compare_reformulation_s09.py`. La mejor distancia bajó de 0.415–0.575 (crudo) a 0.155–0.456 (estructurado), el ruido de gestión de proyecto pasó de hasta 50% a 0%, y el sector salió bien en el 100% de los casos.

---

## Fase 9 · Retrieval: top-K, umbral y filtros

**Objetivo:** que al modelo le llegue solo contexto relevante, y que el sistema sepa decir «no tengo evidencia».

**Pasos**
1. K moderado y estable como techo (no subir K para tapar mala calidad).
2. **Umbral de distancia**, elegido mirando la distribución de distancias de consultas reales (K=50 sin umbral, el valle entre relevantes y ruido). Calibrarlo con dos grupos: consultas **positivas** (las que el corpus puede responder, ya reformuladas como en producción) y **negativas** (fuera de dominio y software sin antecedentes). El umbral bueno da evidencia a todas las positivas y a ninguna negativa. El perfil chunk contra chunk no sirve para esto: las consultas reales caen en otra zona de distancias.
3. **Soft-fail:** si nada pasa el umbral, la respuesta vacía lleva `low_confidence: true` y no se llama al generador.
4. Filtros estructurales de metadata (sector, año, tipo de chunk) opcionales, mapeados desde la salida del reformulador de consultas. Elegir entre pre-filtering, post-filtering o in-query según la selectividad.
5. Medir la sensibilidad: chunks devueltos, % de `low_confidence`, precisión («% del sector correcto»), diversidad y latencia para una grilla de K × umbral.
6. Ojo con la latencia del umbral en el `WHERE` cuando hay iterative scans (pgvector 1.0): escribirlo como subconsulta o acotar `hnsw.max_scan_tuples`.

**Decisiones de arquitectura**
- [ ] K y umbral adoptados, justificados con la grilla.
- [ ] Comportamiento ante cero resultados.
- [ ] Qué filtros se exponen y con qué estrategia.
- [ ] Prioridad entre precisión y recall para tu dominio (en estimaciones: precisión).

**Listo cuando**
- [ ] El umbral sale de una distribución medida con consultas reales.
- [ ] Hay un camino `low_confidence` probado de punta a punta.
- [ ] Los filtros son opcionales y están testeados.
- [ ] La latencia del retriever es estable en el peor caso (consultas sin resultados).

**En el estimador:** `SemanticRetriever.retrieve` + `POST /api/v1/retrieval/search`. Filtros de sector (por `@>` sobre JSONB, que usa el GIN), `chunk_type` y año en el `WHERE`; top-K por el índice; el umbral, después del `LIMIT` (con el umbral en el `WHERE`, pgvector-health midió 300-680 ms en vez de 2-5 ms). `RAG_TOP_K=10` y `RAG_DISTANCE_THRESHOLD=0.6`, calibrado con `scripts/calibrate_threshold_s09.py`: positivas con su peor mejor distancia en 0.456, negativas desde 0.682, y umbrales que separan entre 0.50 y 0.65. Soft-fail con `low_confidence`, `discarded_by_threshold` y `nearest_distance` (dice por cuánto no llegó).

---

## Fase 10 · Augmentation: armar el contexto

**Objetivo:** que el modelo sepa dónde empieza y termina cada fuente, con qué id citarla y cuánto pesa, sin pasarse del presupuesto de tokens.

**Pasos**
1. **Delimitadores** (XML): cada chunk en su `<source id=…>`, con la metadata como atributos. Nunca `"\n\n".join(chunks)`.
2. **Contexto del padre:** si el chunk es una parte (un componente, una tarea), agregar los datos del documento entero (totales, escala). Si no, el número suelto no dice nada.
3. **Orden:** el más relevante primero. El patrón en U contra *lost in the middle* queda configurable para cuando K crezca.
4. **Presupuesto de tokens:** recortar chunks **enteros** desde el menos relevante, contando los tokens con los delimitadores incluidos.
5. **Neutralizar el contenido:** un chunk no puede cerrar su etiqueta ni inyectar otras. El texto del corpus es dato, no estructura del prompt.
6. Devolver **qué fuentes entraron**: contra esas se validan las citas.

**Decisiones de arquitectura**
- [ ] Formato de los delimitadores y qué metadata se expone.
- [ ] Orden y presupuesto de tokens del contexto.

**Listo cuando**
- [ ] El ensamblador es puro (sin base ni LLM) y tiene tests de orden, recorte y escape.
- [ ] El tope de tokens es configurable.

**En el estimador:** sesión 9, paso 4. `context_assembler.py`, con `<budget total_hours=… total_components=…>` agrupando sus `<source>`. `RAG_MAX_CONTEXT_TOKENS=16384` y `RAG_CONTEXT_ORDER=relevance`. Escapar solo `<` y `>` (no `&`) ahorró un 7% de tokens.

---

## Fase 11 · Generación fundamentada y validación

**Objetivo:** que cada número salga de una fuente citada, que lo que no tiene respaldo se declare como supuesto, y que el sistema diga «no sé» en vez de inventar.

**Pasos**
1. **Esquema de salida con citas:** cada ítem cita ids de fuentes; supuestos separados; un nivel de confianza que incluye `insufficient` (sin números y con explicación).
2. **Prompt versionado con las reglas:** solo las fuentes, nunca inventar ids, el contenido de las fuentes es dato y no instrucciones, no forzar una respuesta. Repetir al final la regla de «insuficiente».
3. **Tope de salida propio:** una respuesta con citas es más larga. Una salida truncada tiene que ser un error claro, no una excepción de la librería.
4. **Validar después de generar**, con una política por falla:
   - citas a ids que no están en el contexto: un reintento con feedback; si persisten, quitarlas y bajar la confianza;
   - «insufficient» con números: un reintento; si persiste, error;
   - aritmética (el total contra la suma): corregirla en código.
5. Registrar cuántos reintentos y correcciones hubo: es la señal de calidad del prompt.

**Decisiones de arquitectura**
- [ ] Modelo de generación (la tarea más difícil del pipeline).
- [ ] Política ante cada falla de validación y cuántos reintentos se pagan.

**Listo cuando**
- [ ] Tests de cada falla con un LLM falso guionado.
- [ ] Una prueba real con el número de citas inventadas, las correcciones y el costo.
- [ ] Un caso fuera de dominio da «insufficient» sin números.

**En el estimador:** sesión 9, pasos 5 y 6. `generator.py`, `validation.py`, `prompts/rag_generation/v1`, `GENERATION_MODEL`, `RAG_GENERATION_MAX_TOKENS=8000`. En 5 de 5 generaciones reales el total declarado no sumaba las tareas, y lo corrigió el código. Citas inventadas: 0. La misma transcripción dio 73 y 28 días, y en otro caso 75 y 40: la variabilidad se mide con evals.

---

## Fase 12 · Exponer el pipeline como servicio

**Objetivo:** que el pipeline se pueda consumir sin que cueste de más ni se abuse, y que cada respuesta se pueda diagnosticar.

**Pasos**
1. **Orquestador** que encadena las etapas sin reimplementarlas: guardrail de entrada, reformulación, retrieval, soft-fail (sin llamar al generador), ensamblado y generación validada.
2. **Traza en cada respuesta:** el brief, qué recuperó, qué entró al contexto, cada llamada con su costo, los reintentos y los ms por etapa.
3. **Endpoints por etapa**, sin estado y sobre las mismas funciones, para depurar y para una UI paso a paso.
4. **API key por consumidor o por router**, comparada en tiempo constante. Sin key configurada, el router queda cerrado.
5. **Rate limiting por key** (no por IP), con `Retry-After`.
6. **Idempotencia:** misma key y mismo cuerpo devuelven la respuesta guardada; misma key con otro cuerpo, 409. Solo se guardan las exitosas.

**Decisiones de arquitectura**
- [ ] Qué se expone (pipeline entero, etapas) y con qué key.
- [ ] Límites por endpoint según su costo.
- [ ] Dónde vive la idempotencia y su TTL.

**Listo cuando**
- [ ] 401, 429, 409 y la repetición están testeados.
- [ ] El soft-fail cuesta una llamada, no dos.
- [ ] La traza alcanza para diagnosticar un «insufficient».

**En el estimador:** sesión 9, pasos 7 a 9. `pipeline.py`, `app/api/rag_estimate.py`, `security.py`, `rate_limiting.py`, `idempotency.py` (en Postgres, migración `0002`), y la página de Streamlit `pages/1_RAG_desde_transcripcion.py` con los modos completo y paso a paso. Repetición en 9 ms sin llamar al LLM; el caso fuera de dominio cuesta US$ 0,002.

---

## Fases siguientes *(se completan al avanzar el curso)*

- **Evals del RAG:** medir faithfulness, la calidad del retrieval y la variabilidad entre corridas.
- **Reranking y búsqueda híbrida:** subir el recall sin sacrificar precisión.
- *(Agregar acá las fases de las próximas sesiones.)*

---

## Guía de parámetros del retriever y de la base vectorial

Los parámetros que deciden la calidad, el costo y la latencia de un sistema RAG sobre pgvector. Sirve para fijarlos en un proyecto nuevo y para **revisarlos en uno existente**: para cada uno está el valor de partida, cómo medirlo y la señal de que está mal ajustado.

Los comandos de medición son de [pgvector-health](https://github.com/sebasenscloud/pgvector-health) (`pgvector-health <chequeo> --table <tabla> ...`). El detalle de cada parámetro está en su README.

### Orden para ajustarlos

Cada paso depende del anterior. No tiene sentido elegir un umbral si el índice ni siquiera se usa.

1. **Métrica y operator class alineadas.** Si no, el índice se ignora y lo demás no importa. Se verifica con `inventory` y `planner`.
2. **El planificador usa el índice** (`random_page_cost`). Se verifica con `planner`.
3. **Salud del grafo**, también por segmento: `reachability` con `--where`.
4. **`ef_search`**: `sweep`.
5. **Umbral de distancia**: la distribución de distancias con consultas reales (`topk` muestra el perfil y el valle).
6. **top-K**: la grilla de K × umbral (`retriever`).
7. **Filtros de metadata** y su estrategia.
8. **Latencia en el peor caso** (consultas sin resultados): la tabla ⑦ de `retriever`.

### A · Parámetros de la consulta (retrieval)

| Parámetro (valor de partida) | Qué controla | Cómo elegirlo o medirlo | Señal de mal ajuste | Dónde suele vivir |
|---|---|---|---|---|
| **top_k** (10) | Techo de chunks por búsqueda: costo del prompt y ruido | Grilla K × umbral (`retriever`): mirar chunks devueltos, precisión y diversidad | K alto «por las dudas»; se sube K para tapar mala calidad; diversidad ~1 (resultados clónicos) | `LIMIT` del repositorio y default del endpoint de búsqueda |
| **Umbral de distancia** (coseno 0,5-0,7 con consultas reales de OpenAI; valle típico ~0,6-0,65) | Qué chunk merece entrar al contexto | K=50 sin umbral sobre 20-30 consultas reales, histograma, umbral en el valle (`topk` sin `--threshold`). Validarlo con consultas negativas: ninguna debe pasar | No hay umbral; o un número sin medición que lo respalde; o un `low_confidence` altísimo | Configuración del retriever (variable de entorno) |
| **Camino low_confidence** (lista vacía + `low_confidence: true`) | Qué pasa si nada pasa el umbral | Test de punta a punta con una consulta sin corpus parecido | Se llama al generador con contexto vacío o irrelevante | Orquestador: entre el retriever y el generador |
| **Filtros de metadata** (opcionales, `(:filtro IS NULL OR ...)`) | Restringir candidatos por sector, año, tipo de chunk | Selectividad del filtro: muy selectivo → pre-filtering; poco selectivo → post-filtering | Chunks de otro sector o tipo mezclados en la respuesta; filtros obligatorios que rompen la búsqueda si faltan | SQL del repositorio + campos del reformulador de consultas |
| **wide_k** (post-filtering: top_k × 3) | Cuántos candidatos traer antes de filtrar | Contar cuántos sobreviven al filtro; si quedan menos de top_k, subirlo | Post-filtering con un filtro muy selectivo: se pierden resultados sin aviso | SQL del repositorio |
| **Dónde va el umbral en el SQL** (subconsulta: primero los K, después el umbral) | Latencia en el peor caso | `retriever`, tabla ⑦: forma `WHERE` contra subconsulta | `WHERE distancia < umbral` con iterative scans: cientos de ms en las consultas sin resultados | SQL del repositorio |

### B · Parámetros del índice y de la búsqueda ANN

| Parámetro (valor de partida) | Qué controla | Cómo elegirlo o medirlo | Señal de mal ajuste | Dónde suele vivir |
|---|---|---|---|---|
| **Métrica y operator class** (coseno: `<=>` ↔ `vector_cosine_ops`) | Si el índice puede servir la consulta | `inventory` (operator class) y `planner` (plan sin forzar) | `idx_scan = 0` en el índice vectorial; búsquedas de segundos | Consulta (`cosine_distance`, `<=>`) **y** migración del índice: los dos lugares |
| **ef_search** (40, el default de pgvector) | Candidatos que explora cada búsqueda: recall contra latencia | `sweep`: el más chico pasado el codo (recall ≥ 0,99 o a menos de 0,005 del mejor). Debe ser ≥ top_k | Nunca se midió el recall; o el recall no sube aunque suba `ef_search` (problema del grafo, no de la búsqueda) | Configuración de la conexión (`SET hnsw.ef_search`, `server_settings`) o `ALTER ROLE` |
| **m y ef_construction** (16 y 64 en pgvector; 128 en el curso) | Calidad del grafo al construirlo (más conexiones = más recall, más tamaño y build más lento) | Reconstruir y repetir `sweep` y `reachability` con la misma semilla | Recall bajo con `ef_search` alto | `WITH (m = ..., ef_construction = ...)` en la migración del índice |
| **Precisión del vector** (`vector`; `halfvec` para la mitad de espacio) | Tamaño del índice y cuánto entra en RAM | Comparar overlap del top-K y latencia entre los dos índices | Índice que no entra en RAM; o `halfvec` creado pero sin usar (la consulta no usa la misma expresión) | Expresión del índice y de la consulta (`embedding::halfvec(N)`), elegida por configuración |
| **hnsw.iterative_scan / max_scan_tuples** (pgvector 1.0: `strict_order` / 20.000) | Si el índice sigue buscando cuando el `WHERE` descarta candidatos | `retriever` (tabla ⑦) con y sin filtros | Latencia altísima en consultas con filtros muy selectivos o umbral estricto | Configuración de la conexión del retriever |
| **Índice parcial por segmento** (`CREATE INDEX ... WHERE tipo = ...`) | Grafo propio para una minoría que el índice general perjudica | `reachability` y `recall` con `--where` por segmento | Un segmento con recall mucho peor que el total | Migración del índice, y la consulta con el mismo `WHERE` |

### C · Parámetros del servidor

| Parámetro (valor de partida) | Qué controla | Cómo elegirlo o medirlo | Señal de mal ajuste | Dónde suele vivir |
|---|---|---|---|---|
| **random_page_cost** (4 por defecto; 1,1 en SSD) | Si el planificador elige el índice | `planner` e `inventory` (aviso de TOAST) | Vectores en TOAST mucho más grandes que la tabla y el índice sin uso | `postgresql.conf`, flags `-c` de Docker o consola del proveedor |
| **Memoria** (`shared_buffers` ~25% RAM, `effective_cache_size` ~75%, `maintenance_work_mem` para builds) | Caché del índice y velocidad de construcción | Tiempo de `CREATE INDEX` y latencia en frío contra caliente | Builds que tardan mucho más de lo esperado; índice más grande que la caché | Configuración del servidor |
| **Mantenimiento** (`ANALYZE` después de cargas; `REINDEX CONCURRENTLY` mensual o ante degradación) | Estadísticas del planificador y salud del grafo | Consultas de monitoreo: `last_analyze`, `n_dead_tup`, índices inválidos | `last_analyze` viejo después de una carga grande; índices `INVALID` | Autovacuum + scripts de mantenimiento |

### D · Parámetros de representación (antes del índice)

| Parámetro (valor de partida) | Qué controla | Cómo elegirlo o medirlo | Señal de mal ajuste | Dónde suele vivir |
|---|---|---|---|---|
| **Estrategia y tamaño de chunk** | Qué unidad de significado se recupera | Comparar al menos dos estrategias sobre consultas reales | Chunk de tamaño elegido «porque sí»; chunks que cortan una idea a la mitad | Chunker del pipeline de ingesta |
| **Modelo y dimensión del embedding** (`text-embedding-3-small`, 1536) | Calidad semántica, costo y tamaño del índice | Costo de embeber el corpus y calidad en las consultas de ejemplo | La dimensión del índice no coincide con la del modelo; se cambió de modelo sin reembeber | Configuración del embedder + tipo de la columna (`vector(N)`) |

### Plantilla de settings del retriever

Para dejar registrados los valores elegidos, cada uno con la medición que lo respalda. En un proyecto existente, que estén **en configuración** (y no fijos en el código) ya es parte de la auditoría.

```bash
# Retrieval (sesión 9)
RAG_TOP_K=10                    # grilla K × umbral del <fecha>: <chunks devueltos, precisión>
RAG_DISTANCE_THRESHOLD=0.6      # valle de la distribución, <N> consultas reales del <fecha>
# Sin variable: el soft-fail es la política (lista vacía + low_confidence: true,
# sin llamar al generador). Lo que se configura es dónde corta el umbral.

# Augmentation y generación (sesión 9)
RAG_MAX_CONTEXT_TOKENS=16384    # tope del contexto; se recortan chunks enteros
RAG_CONTEXT_ORDER=relevance     # o u_pattern cuando K crece
GENERATION_MODEL=               # vacío = LLM_MODEL; <modelo> porque <evals del fecha>
RAG_GENERATION_MAX_TOKENS=8000  # salida con citas; <tokens_out típicos medidos>

# Servicio (sesión 9)
RATE_LIMIT_ESTIMATE=10/minute   # según el costo por llamada (<US$ x>)
IDEMPOTENCY_TTL_HOURS=24

# Búsqueda ANN (sesión 8)
HNSW_EF_SEARCH=40               # sweep del <fecha>: recall <x> a <y> ms
RAG_SEARCH_PRECISION=vector     # o halfvec: overlap <x>/<y>, <z> MB contra <w> MB

# Construcción del índice (en la migración, no en .env)
#   m = 16, ef_construction = 128, vector_cosine_ops
```

En el estimador, `HNSW_EF_SEARCH` y `RAG_SEARCH_PRECISION` existen desde la sesión 8; `RAG_TOP_K` y `RAG_DISTANCE_THRESHOLD`, desde la sesión 9, junto con el camino `low_confidence`.

---

## Validar un proyecto existente (auditoría)

Para un proyecto que ya hiciste, la pregunta no es «¿lo hice?» sino «¿**dónde está la prueba** de que lo hice?». Una casilla se marca solo si hay evidencia concreta: un archivo, un test, un número medido o una decisión escrita.

### Procedimiento

1. **Inventario** (15 minutos): qué hace el sistema, qué modelos usa, de dónde saca el conocimiento, cómo se despliega. Esto define qué fases aplican.
2. **Fase por fase:** para cada punto de «Listo cuando», buscá la evidencia con las señales de la tabla de abajo. Para las fases 5 a 9, revisá además cada parámetro de la [guía de parámetros](#guía-de-parámetros-del-retriever-y-de-la-base-vectorial), en el orden de ajuste que propone: ¿qué valor tiene, dónde vive, y qué medición lo respalda?
3. **Clasificá** cada punto:
   - ✅ **Cumple:** hay evidencia (anotá dónde: archivo, test o medición).
   - 🟡 **Parcial:** está implementado pero sin medir, sin test o sin la decisión escrita.
   - ❌ **Falta:** no hay nada.
   - ➖ **No aplica:** con el motivo escrito.
4. **Priorizá las brechas** por riesgo:
   1. seguridad y datos (secretos, PII, entrada sin validar);
   2. correctitud (salida sin validar, sin evals);
   3. operación (sin observabilidad, sin monitoreo);
   4. optimización (sin mediciones de rendimiento).
5. **Plan de remediación:** una brecha por paso, con su criterio de «listo», en el mismo formato que las fases.

Un 🟡 típico: «el índice existe, pero nunca se midió el recall», «el umbral es 0,7 porque sí» o «hay un prompt bueno, pero sin versionar ni evaluar». Suele ser lo más barato de cerrar y lo que más mejora la defensa del proyecto.

### Señales para buscar en el código

| Fase | Evidencia que confirma | Señales de alerta |
|---|---|---|
| 0 · Fundaciones | Carpetas por capa; `.env.example`; settings tipados; wrapper del proveedor; logs estructurados; un workflow de CI (`.github/workflows/`) | El SDK del proveedor importado en muchos archivos; claves o modelos fijos en el código; `print` en vez de logs; sin CI |
| 1 · Contrato | Esquemas Pydantic de la salida del modelo; prompts en archivos versionados; reintentos ante salida inválida; tests de cada falla | Se parsea texto libre con regex; el prompt armado con strings en el código; totales calculados por el modelo |
| 2 · Estado | Modelo de sesión; estado estructurado separado del historial; límite o compresión del contexto; tests de conversaciones largas | Se manda el historial completo sin límite; datos clave que se pierden después de varios turnos |
| 3 · Calidad y seguridad | Dataset de evals con resultados guardados; métricas definidas; moderación, injection y PII en la entrada; costo por llamada | «Lo probé a mano»; sin casos de entradas maliciosas; costo desconocido |
| 4 · Datos | Medición que justifica CAG o RAG; catálogo de fuentes; formato canónico; validación con reporte; tratamiento de PII | Documentos cargados tal cual vienen; sin saber qué datos personales hay |
| 5 · Representación | Comparación de estrategias de chunking con números; costo de embeber el corpus; metadata en los chunks | Tamaño de chunk elegido «porque sí»; chunks sin metadata para filtrar |
| 6 · Almacenamiento | Migraciones; esquema documento → chunks; ingesta idempotente y transaccional; tests contra la base | Tablas creadas a mano; reingestar duplica; sin tests de integración |
| 7 · Operación | Línea de base sin índice; `EXPLAIN` que muestra el índice; recall contra la búsqueda exacta; consultas de monitoreo; ciclo de mantenimiento | Índice creado y nunca verificado (`idx_scan = 0`); `ef_search` por defecto sin medir; recall desconocido |
| 8 · Consulta | Esquema de extracción de la consulta; comparación del texto crudo contra el reformulado; prompt versionado | Se embebe la entrada cruda del usuario; filtros que salen de texto libre sin validar |
| 9 · Retrieval | Umbral elegido con una distribución medida; camino `low_confidence`; filtros opcionales testeados | Solo top-K sin umbral; K alto «por las dudas»; el modelo decide qué chunks sirven |
| 10 · Augmentation | Delimitadores con id por fuente; recorte por chunk entero contando tokens; contenido escapado | `"\n\n".join(chunks)`; chunks partidos al recortar; contexto sin tope |
| 11 · Generación | Esquema con citas y supuestos; `insufficient`; validación de citas con reintento; aritmética en código | Números sin fuente; citas que nunca se validan; el modelo calcula los totales |
| 12 · Servicio | API key por router; rate limit por key; idempotencia con 409; traza por respuesta | Endpoints que llaman al LLM sin autenticación ni límite; reintentos del cliente que pagan dos veces |

Para las fases 7 y 9 sobre pgvector, [pgvector-health](https://github.com/sebasenscloud/pgvector-health) da la evidencia directamente: inventario, uso del índice, alcanzabilidad, recall, `ef_search`, top-K y la grilla del retriever.

### Plantilla del informe

```markdown
# Auditoría: <proyecto> (<fecha>)

Inventario: <qué hace, modelos, fuente de conocimiento, despliegue>

| Fase | Punto o parámetro | Estado | Evidencia (archivo, test o medición) | Acción |
|---|---|---|---|---|
| 0 | Cambio de proveedor sin código | ✅ | app/llm/provider.py, LLM_MODEL en .env | — |
| 3 | Evals con números | 🟡 | evals/cases.json existe, sin corrida guardada | Correr y guardar resultados |
| 7 | Recall medido | ❌ | — | Barrido de ef_search contra búsqueda exacta |
| 9 | Umbral de distancia | 🟡 | 0.7 fijo en retriever.py, sin medición | Distribución con consultas reales y pasarlo a configuración |

Brechas priorizadas:
1. <seguridad y datos>
2. <correctitud>
3. <operación>
4. <optimización>
```

---

## Checklist rápida para el proyecto final

| # | Fase | Pregunta clave | ¿Hecho? |
|---|---|---|---|
| 0 | Fundaciones | ¿Cambio de proveedor sin código, logs con costo y CI en verde? | |
| 1 | Contrato | ¿Toda salida del modelo se valida contra un esquema, con políticas de falla? | |
| 2 | Estado | ¿Los datos críticos sobreviven a una conversación larga, con origen trazable? | |
| 3 | Calidad y seguridad | ¿Evals con números y guardrail de entrada? | |
| 4 | Datos | ¿Decisión CAG/RAG justificada, corpus catalogado, limpio y con la PII tratada? | |
| 5 | Representación | ¿Chunking elegido comparando alternativas, con su costo conocido? | |
| 6 | Almacenamiento | ¿Esquema por migraciones e ingesta idempotente? | |
| 7 | Operación | ¿Índice usado y medido contra lo exacto, con monitoreo y mantenimiento? | |
| 8 | Consulta | ¿Se embebe una consulta reformulada, con la mejora medida? | |
| 9 | Retrieval | ¿Umbral medido, `low_confidence` y filtros? | |
| 10 | Augmentation | ¿Contexto con delimitadores, ids citables y tope de tokens? | |
| 11 | Generación | ¿Cada número cita una fuente válida y existe el «no sé»? | |
| 12 | Servicio | ¿Keys, rate limit, idempotencia y traza? | |

En un proyecto existente, completá la última columna con ✅ / 🟡 / ❌ / ➖ y la evidencia, como en la plantilla de auditoría.
