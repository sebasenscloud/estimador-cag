# Diagnóstico arquitectónico — Sesión 09 (ejercicio previo)

Estado del servicio IA `estimador-cag` al cierre de la Sesión 08, qué pasa cuando le llega una
transcripción cruda, los fallos concretos que eso deja a la vista y la propuesta para cerrar el
circuito transcripción → estimación.

> Las observaciones van en español; los comandos, payloads y nombres de campo, en inglés. Todo lo
> que aparece en la sección 2 es **salida real** del sistema (11/12/2026), reproducible con
> `scripts/trace_s09.py`. Corpus: los 17 presupuestos de `data/budgets_sample.json` → 60 chunks
> (los 30.100 chunks sintéticos de la Sesión 8 se borraron antes del trace).

> **Fidelidad con nuestro repo.** El enunciado habla de `ingest/`, `embedding_pipeline/`,
> `storage/` y de un backend Rails. En este proyecto el frontend es **Streamlit**
> (`streamlit_app.py`), que llama a FastAPI directo: no hay backend de negocio aparte. El servicio
> IA vive en `app/ingestion/` (pipeline batch) y `app/generation/rag/` (`chunking/`, `embedding/`,
> `store/`, `retriever.py`). A diferencia del curso, ya hay índice **HNSW** (Sesión 8 en vivo).

---

## 1. Diagrama de la arquitectura actual (cierre S08)

El borde amarillo marca el último eslabón que funciona: `/api/v1/search` devuelve **chunks con
distancias**. No existe ninguna flecha que vaya de una transcripción a una estimación fundamentada.
El `/estimate` que sí existe es el **CAG** de las sesiones 2–5: estima con un prompt fijo y no usa
nada del corpus vectorizado.

```mermaid
flowchart TB
    subgraph FE["① Frontend — Streamlit (streamlit_app.py)"]
        UI["Chat de estimación + sesiones"]
    end

    subgraph BIZ["② Backend de negocio"]
        NONE["(no existe: Streamlit llama a FastAPI directo)"]
    end

    subgraph AI["③ Servicio IA — FastAPI (app/)"]
        direction TB

        subgraph API["app/api (transporte)"]
            EpEst["POST /api/v1/estimate (+ /stream)<br/>POST /api/v1/sessions/{id}/estimate"]
            EpRuns["POST /api/v1/ingestion/runs"]
            EpIngest["POST /api/v1/embeddings/ingest"]
            EpCompare["POST /api/v1/embeddings/compare"]
            EpSearch["POST /api/v1/search<br/>query ≤ 2000 caracteres · k ≤ 50"]
        end

        subgraph CAG["app/domain + app/generation/cag (Sesiones 2–5)"]
            Est["EstimationService<br/>prompt fijo + Instructor → EstimationResult"]
        end

        subgraph OFFLINE["app/ingestion (batch, Sesión 6)"]
            Catalog["catalog → loader → parser<br/>→ cleaning → PII"]
        end

        subgraph RAG["app/generation/rag (Sesiones 7–8)"]
            Chunk["chunking/<br/>JSONStructuralChunker<br/>1 chunk = 1 componente"]
            Embed["embedding/<br/>OpenAIEmbedder<br/>text-embedding-3-small · 1536d"]
            Store[("store/ — pgvector<br/>documents + chunks<br/>HNSW vector_cosine_ops")]
            Retr["retriever.py<br/>SemanticRetriever (k-NN, sin umbral ni filtros)"]
        end
    end

    UI --> EpEst --> Est
    EpRuns --> Catalog
    EpIngest --> Chunk --> Embed --> Store
    EpSearch --> Retr
    Retr -->|"embed_one(query)"| Embed
    Retr -->|"ORDER BY embedding <=> q LIMIT k"| Store
    Store -->|"top-k chunks + distance"| Retr
    Retr -->|"SearchResponse"| EpSearch

    EpSearch -. "⛔ FIN: devuelve chunks, no una estimación" .-> END(["❓ transcripción → estimación<br/>NO EXISTE"])

    classDef done fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px;
    classDef edge fill:#fff8e1,stroke:#f9a825,stroke-width:3px,stroke-dasharray:4 3;
    classDef missing fill:#ffebee,stroke:#c62828,stroke-width:2px,stroke-dasharray:6 4,color:#b71c1c;
    classDef absent fill:#f5f5f5,stroke:#9e9e9e,color:#616161;

    class Catalog,Chunk,Embed,Store,Retr,EpIngest,EpCompare,EpRuns,EpEst,Est done;
    class EpSearch edge;
    class END missing;
    class NONE absent;
```

**Lectura.** Hay dos mundos que no se tocan: (a) el **CAG** (`/estimate`), que estima sin mirar
presupuestos históricos, y (b) el **RAG a medias** (`/embeddings/ingest` + `/search`), que sabe
recuperar presupuestos parecidos pero no hace nada con ellos. La Sesión 9 tiene que unirlos.

---

## 2. Trace anotado de `02_ambiguous.txt`

Cliente: Casa Castaño, tienda gourmet física. Quiere «vender por internet», «algo de puntos o un
club», «un panel con los pedidos del día y el stock», «que paguen con tarjeta» y, al final, «un
correo al comprar». Divaga (la tienda del 92, la sobrina, el primo en Francia).

**Preparación (una vez):**

```bash
docker compose up -d postgres
uv run alembic upgrade head
# corpus real: 17 presupuestos → 60 chunks (409 = ya ingestado, no duplica)
uv run uvicorn app.main:app --port 8000 &
uv run python -m scripts.query_examples
```

**Trace** (script de cliente, no agrega comportamiento al servicio):

```bash
uv run python -m scripts.trace_s09 examples/transcripts/02_ambiguous.txt
```

### Paso 1 — Embeber la transcripción completa

```text
transcripción   : examples/transcripts/02_ambiguous.txt (2854 caracteres)
modelo          : text-embedding-3-small
dimensionality  : 1536
l2_norm         : 0.999812
first_component : 0.006241
last_component  : 0.018997
```

> **Comentario.** Un único vector de 1536 números resume **toda** la reunión: la tienda de 1992, la
> fidelización, el panel, el pago con tarjeta, el primo en Francia y el correo. Es el promedio
> semántico de cinco pedidos distintos más charla: representa «de qué se habló», no «qué hay que
> construir». La norma ≈ 1 confirma que OpenAI devuelve vectores normalizados, así que la distancia
> coseno ordena igual que el producto interno.

### Paso 2 — Búsqueda semántica (`POST /api/v1/search`, k=5)

```bash
jq -Rs '{query: ., k: 5}' examples/transcripts/02_ambiguous.txt \
  | curl -s -X POST http://localhost:8000/api/v1/search \
      -H "Content-Type: application/json" --data-binary @- | jq
```

Respuesta real:

```json
{
  "detail": [
    {
      "type": "string_too_long",
      "loc": ["body", "query"],
      "msg": "String should have at most 2000 characters",
      "input": "Reunión exploratoria — sin título claro todavía\nCliente: Rubén Castaño …"
    }
  ]
}
```

> **Comentario.** **422**: el endpoint ni siquiera acepta la transcripción. `SearchRequest` limita
> `query` a 2000 caracteres (pensado para consultas cortas) y las tres transcripciones de ejemplo
> lo superan (2018, 2929 y 2449 caracteres). Para ver qué devolvería, el script corre el **mismo
> `SemanticRetriever`** que usa el endpoint, salteando solo la validación HTTP:

```text
search_time_ms  : 824
   #  chunk  distance  sector          budget_id     contenido
   1     16    0.6083  ecommerce       BUD-2024-005  Component: Product catalog API (150 h)
   2     17    0.6138  ecommerce       BUD-2024-005  Component: Cart and checkout service (140 h)
   3     18    0.6372  ecommerce       BUD-2024-005  Component: Personalized recommendations (110 h)
   4     19    0.6387  ecommerce       BUD-2024-005  Component: Storefront PWA (60 h)
   5     27    0.6443  ecommerce       BUD-2024-008  Component: Returns portal (140 h)

  banda de distancias: 0.6083 – 0.6443 (diferencia 0.0361)
```

<details>
<summary>JSON crudo (recortado a dos hits; el resto tiene la misma forma)</summary>

```json
{
  "k": 5,
  "search_time_ms": 824,
  "results": [
    {
      "chunk_id": 16,
      "document_id": 5,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Product catalog API\nDescription: GraphQL catalog API with faceted search, inventory availability and multi-currency pricing backed by Elasticsearch.\nTech stack: node, graphql, elasticsearch\nComplexity: medium\nEstimated hours: 150",
      "distance": 0.608259,
      "metadata": {"year": 2024, "chunk_id": "BUD-2024-005::CATALOG-001", "budget_id": "BUD-2024-005",
                   "complexity": "medium", "component_id": "CATALOG-001", "client_sector": "ecommerce",
                   "estimated_hours": 150, "main_technology": "node"}
    },
    {
      "chunk_id": 27,
      "document_id": 8,
      "chunk_type": "budget_component",
      "content": "[Project: Fashion returns management and resale portal]\n[Client sector: ecommerce | Year: 2023 | Main tech: dotnet]\n\nComponent: Returns portal\nDescription: Self-service returns portal with label generation, reason capture and automatic restock or resale routing.\nTech stack: dotnet, sqlserver\nComplexity: medium\nEstimated hours: 140",
      "distance": 0.64432,
      "metadata": {"year": 2023, "chunk_id": "BUD-2024-008::RET-001", "budget_id": "BUD-2024-008",
                   "complexity": "medium", "component_id": "RET-001", "client_sector": "ecommerce",
                   "estimated_hours": 140, "main_technology": "dotnet"}
    }
  ]
}
```

</details>

### Paso 3 — Lectura de los chunks devueltos

| # | Chunk (componente) | Presupuesto / sector | Distancia | ¿Sirve para Casa Castaño? |
|---|---|---|---|---|
| 1 | `CATALOG-001` Product catalog API · 150 h | `BUD-2024-005` headless storefront / ecommerce | 0.6083 | **Parcial.** Necesita un catálogo, pero GraphQL + Elasticsearch + multimoneda es muchísimo más de lo que pide una tienda gourmet. |
| 2 | `CART-002` Cart and checkout service · 140 h | `BUD-2024-005` / ecommerce | 0.6138 | **Sí, parcial.** Es el «que paguen con tarjeta y no abandonen el carrito», pero con motor de promociones e impuestos: sobredimensionado. |
| 3 | `RECO-003` Personalized recommendations · 110 h | `BUD-2024-005` / ecommerce | 0.6372 | **No.** El cliente nunca pidió recomendaciones; entra solo por pertenecer al mismo proyecto. |
| 4 | `STORE-004` Storefront PWA · 60 h | `BUD-2024-005` / ecommerce | 0.6387 | **Parcial.** Una tienda online sí; SSR para SEO no lo mencionó. |
| 5 | `RET-001` Returns portal · 140 h | `BUD-2024-008` returns / ecommerce | 0.6443 | **No.** Devoluciones de moda: nada que ver con lo que pidió. |

> **Comentario honesto.** El sector está bien (los cinco son ecommerce: «vender por internet»
> arrastra bien), pero el resultado es **pobre para estimar**:
>
> 1. **Distancias comprimidas.** El top-5 cae en una banda de 0.036, y los **60 chunks del corpus**
>    entero quedan entre 0.608 y 0.775. El sistema no tiene una opinión fuerte sobre nada.
> 2. **Resultados clónicos.** 4 de 5 son del mismo presupuesto (`BUD-2024-005`), así que el top-5
>    aporta solo **2 presupuestos distintos** como evidencia.
> 3. **Lo más útil quedó afuera.** El presupuesto que más se parece a la escala real del cliente,
>    el MVP `BUD-2024-017` (160 h en total: «Pay with card», «Admin page», «Order email»), aparece
>    recién en los puestos **7, 8, 9, 11, 20 y 22**.
>
> **Contraprueba (medida aparte, no es parte del servicio):** escribiendo a mano un brief en inglés
> técnico («Small online store for a gourmet food shop: product catalog, cart and card payment
> checkout, loyalty points, admin panel for orders and stock, order confirmation email»), el mejor
> chunk baja de **0.608 a 0.443**, el MVP entra al top-5 (puestos 4 y 5) y aparecen 3 presupuestos
> distintos. La información estaba en el corpus; lo que falla es la consulta.

---

## 3. Diagnóstico: cinco fallos identificados

### Fallo 1 — La transcripción se usa como consulta, y una transcripción no es una consulta
- **Problema observado:** al embeber los 2854 caracteres de `02_ambiguous.txt`, el top-5 queda en
  una banda de 0.036 y todo el corpus entre 0.608 y 0.775 (paso 3). Con un brief manual el mejor
  chunk baja a 0.443.
- **Causa probable:** no hay ninguna etapa entre la transcripción y `embed_one`: se embebe el texto
  crudo, con cinco intenciones y la charla incluidas.
- **Propuesta de solución:** una etapa de **comprensión de la consulta** que destile la
  transcripción en un brief estructurado (qué se construye, features, sector, restricciones) y
  derive de ahí la consulta de búsqueda.

### Fallo 2 — Idioma y registro distintos entre consulta y corpus
- **Problema observado:** la transcripción es español coloquial («un panel con el café», «que no se
  me vayan en el último paso»); los chunks son inglés técnico («Stateless cart service with
  promotion engine…»). El brief manual en inglés técnico mejoró la distancia en 0.165 sin cambiar
  nada más (paso 3, contraprueba).
- **Causa probable:** el mismo modelo de embedding se aplica a textos de idioma y registro muy
  distintos, sin normalizar la consulta.
- **Propuesta de solución:** reescribir la consulta en el **mismo idioma y registro que el corpus**
  (spec técnica en inglés) antes de embeber. Encaja dentro de la etapa del Fallo 1.

### Fallo 3 — El retriever devuelve siempre k resultados, sin umbral, sin filtros y sin diversidad
- **Problema observado:** devuelve 5 resultados aunque el mejor esté a 0.608 y el quinto sea un
  portal de devoluciones que no tiene nada que ver: no hay forma de que diga «esto no alcanza».
  Además, 4 de los 5
  son del mismo presupuesto, y el retriever no ofrece forma de acotar por sector, año o tipo de
  chunk aunque la metadata está guardada (`client_sector`, `year`, `complexity`).
- **Causa probable:** `ChunkStore.search` es un `ORDER BY embedding <=> q LIMIT k` puro: no hay
  umbral de distancia, no se usa la metadata en un `WHERE` y no hay señal de «no hay evidencia
  suficiente».
- **Propuesta de solución:** un **retriever con umbral de distancia, filtros estructurales sobre la
  metadata** (derivados del brief) **y aviso de baja confianza** (`low_confidence`) cuando nada
  supera el umbral. Por lo medido con pgvector-health, el umbral va **después del `LIMIT`**
  (subconsulta), no en el `WHERE`: con los *iterative scans* de pgvector 1.0, ponerlo en el `WHERE`
  costó 300–2500 ms contra 2–13 ms.

### Fallo 4 — No hay etapa de generación conectada al retrieval
- **Problema observado:** la última salida viva del camino RAG es una lista de chunks (paso 2); el
  `/estimate` que sí produce estimaciones es el CAG, que no consulta el corpus. Ninguna estimación
  cita un presupuesto histórico.
- **Causa probable:** `EstimationService` y `SemanticRetriever` no se conocen: no hay armado de
  contexto ni prompt que use lo recuperado.
- **Propuesta de solución:** una etapa de **generación fundamentada** que reciba los presupuestos
  recuperados, produzca una estimación validada con Instructor y **cite las fuentes**, con una
  salida explícita de «contexto insuficiente» cuando no alcanza.

### Fallo 5 — La granularidad del chunk pierde el contexto del presupuesto padre
- **Problema observado:** cada hit es un componente suelto («Cart and checkout service · 140 h»).
  El MVP de 160 h en total queda partido en seis chunks de 12 a 40 h que aparecen dispersos (puestos
  7 a 22), y nada dice que juntos forman un proyecto entero de la escala del cliente.
- **Causa probable:** `JSONStructuralChunker` produce un chunk por componente (bueno para recuperar
  con precisión), pero ningún paso reconstruye el nivel «presupuesto»: total de horas, cantidad de
  componentes, alcance.
- **Propuesta de solución:** un **ensamblador de contexto** que, después de recuperar, agrupe los
  chunks por `budget_id`, adjunte los totales del presupuesto padre y los presente al modelo como
  fuentes delimitadas y citables.

### Otros (menor prioridad)
- **El endpoint rechaza transcripciones:** `query` ≤ 2000 caracteres da 422 con las tres
  transcripciones de ejemplo. Con la etapa del Fallo 1 la consulta pasa a ser un brief corto y el
  límite deja de molestar, pero la API de estimación tiene que aceptar textos largos.
- **Hueco de cobertura del corpus:** el cliente pide fidelización («puntos o un club») y el corpus no
  tiene ningún componente de loyalty (0 menciones). Ningún retriever puede recuperar lo que no
  existe: la generación tiene que decirlo y no inventarlo.
- **`/api/v1/search` es público:** no tiene API key ni rate limiting. Hoy da igual, pero al volverse
  pieza del flujo de estimación (y gastar en OpenAI por llamada), hay que protegerlo.

---

## 4. Propuesta de evolución arquitectónica

Mismas tres capas. Se agregan **cinco cajas nuevas** (rojo) dentro del servicio IA, entre la
transcripción y la estimación; ingesta, embedder y store (verde) se reutilizan tal cual.

```mermaid
flowchart TB
    subgraph FE["① Frontend — Streamlit"]
        UI["Pantalla «estimar desde transcripción»"]
    end
    subgraph BIZ["② Backend de negocio"]
        NONE["(sigue sin existir)"]
    end

    subgraph AI["③ Servicio IA — FastAPI"]
        direction TB
        EpNew["🆕 POST /estimate/from-transcript<br/>API key + rate limit + idempotencia"]
        QU["🆕 Query Understanding<br/>transcripción → brief estructurado<br/>(sector, tipo, features) + consulta técnica EN"]
        Retr2["🆕 Retriever con umbral + filtros<br/>WHERE metadata · top-K · umbral tras el LIMIT<br/>→ low_confidence si no hay evidencia"]
        Embed["embedding/ OpenAIEmbedder<br/>(reutilizado)"]
        Store[("store/ pgvector + HNSW<br/>(reutilizado)")]
        Asm["🆕 Context Assembler<br/>agrupa por budget_id + totales del padre<br/>&lt;source id=…&gt; citables · recorte por tokens"]
        Gen["🆕 Generación fundamentada<br/>LLM + Instructor → estimación con citas<br/>o «contexto insuficiente»"]
        Val["🆕 Validación de citas<br/>¿cada fuente citada fue recuperada?"]
    end

    UI --> EpNew --> QU
    QU -->|"brief + consulta normalizada"| Retr2
    Retr2 --> Embed
    Retr2 -->|"filtros + k-NN"| Store
    Store -->|"chunks + distancia"| Retr2
    Retr2 -->|"chunks relevantes + metadata"| Asm
    Asm -->|"contexto delimitado"| Gen
    Gen --> Val -->|"estimación citada"| EpNew

    classDef done fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px;
    classDef new fill:#ffebee,stroke:#c62828,stroke-width:2px;
    classDef absent fill:#f5f5f5,stroke:#9e9e9e,color:#616161;
    class Store,Embed done;
    class EpNew,QU,Retr2,Asm,Gen,Val new;
    class NONE absent;
```

**Responsabilidades y flujo.** *Query Understanding* recibe la transcripción y emite un **brief
estructurado** más una consulta en inglés técnico (Fallos 1 y 2). El *retriever* usa el brief para
filtrar por metadata, corta por umbral de distancia y avisa con `low_confidence` cuando no hay
evidencia (Fallo 3). El *Context Assembler* agrupa por presupuesto, suma los totales del padre y
envuelve cada fuente en un bloque citable (Fallo 5). *Generación* produce la estimación citando esas
fuentes o declara «contexto insuficiente» (Fallo 4), y *Validación* rechaza citas a fuentes que no
se recuperaron. **La pieza más crítica es *Query Understanding*:** la contraprueba muestra que con
el mismo corpus, el mismo modelo y el mismo índice, solo cambiar la consulta mejoró la distancia en
0.165 y metió en el top-5 el presupuesto de escala correcta. Sin ella, todo lo de aguas abajo se
fundamenta en evidencia equivocada.
