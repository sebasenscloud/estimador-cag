# Arquitectura en capas

Desde la Sesión 7, `app/` se organiza en capas, siguiendo `estimator/app/` de
la rama `session_07_live` del curso. El árbol de carpetas cuenta la
arquitectura: las tres estrategias para darle contexto al modelo (CAG, RAG y
agentes) viven en `generation/`, una al lado de la otra.

```
app/
├── main.py, config.py, logging_config.py
├── api/            ← HTTP: routers finos, traducen errores a status codes
├── domain/         ← casos de uso del estimador y sus schemas
├── generation/     ← cómo se arma el contexto del modelo
│   ├── cag/            cache de respuestas (exact match)
│   ├── conversation/   sesiones, compresión (resumen + anclas), tier, metadata
│   ├── agentic/        Actor-Critic-Boss
│   └── rag/            chunking, embeddings, store pgvector (S7-S8); reformulación,
│                       retriever, contexto, generación, validación y pipeline (S9)
├── foundation/     ← infraestructura: LLM, prompts, guardrails, adjuntos
└── ingestion/      ← preparar el corpus (Sesión 6): catálogo, Document, limpieza, PII
```

## Dependencias: de arriba hacia abajo

```
api  →  domain  →  generation  →  foundation
                        ↘ ingestion ↗
```

| Capa | Qué contiene | Puede importar de |
|---|---|---|
| `api` | `estimations`, `sessions`, `ingestion`; S8-S9: `embeddings`, `search`, `retrieval`, `rag_estimate`, `security`, `rate_limiting` | `domain`, `ingestion`; los routers de RAG, `generation.rag` (ver abajo) |
| `domain` | `estimation_service`, `session_estimation_service`, `schemas/` | `generation`, `foundation` |
| `generation` | `cag`, `conversation`, `agentic`, `rag` | `foundation` (y los schemas de `domain`) |
| `foundation` | `llm/` (wrapper, métricas), `prompts/`, `guardrails/`, `attachments/` | nada de las capas de arriba |
| `ingestion` | catálogo, loaders, parsers, Document, limpieza, PII | `foundation`, `config` |

La regla importante es la de `foundation`: no conoce a nadie de arriba, así
que se puede cambiar de proveedor de LLM o de prompts sin tocar la lógica.
Una excepción honesta, igual que en el curso: piezas de `generation` usan los
schemas de `domain` (`EstimationResult`, `ProjectMetadata`), porque son el
contrato de lo que se genera.

## Dónde quedó cada pieza

| Antes (Sesiones 4-6) | Ahora |
|---|---|
| `routers/*` | `api/*` |
| `services/estimation.py` | `domain/estimation_service.py` |
| `services/session_estimation.py` | `domain/session_estimation_service.py` |
| `schemas/*` | `domain/schemas/*` |
| `schemas/llm.py` | `foundation/llm/metrics.py` |
| `services/llm_wrapper.py` | `foundation/llm/wrapper.py` |
| `prompts/`, `guardrails/`, `attachments/` | `foundation/prompts/`, `foundation/guardrails/`, `foundation/attachments/` |
| `prompts/summary/` | `foundation/prompts/conversation_summary/` |
| `cache/exact.py` | `generation/cag/exact.py` |
| `sessions.py` | `generation/conversation/models.py` |
| `compression.py`, `anchors.py` | `generation/conversation/compression/policy.py`, `.../anchors.py` |
| `tiers.py` | `generation/conversation/tier_resolver.py` |
| `services/metadata_extractor.py` | `generation/conversation/metadata_extractor.py` |
| `services/critic.py`, `services/boss.py` | `generation/agentic/` |
| `rag/embedding.py`, `rag/similarity.py` | `generation/rag/embedding/embedder.py`, `generation/rag/analysis/similarity.py` |

## Diferencias con el curso

- `generation/conversation/models.py` reúne modelos, historial y el
  `SessionStore` (el curso los separa en `models.py` y `store.py`); la
  compresión y el resumidor viven juntos en `compression/policy.py`.
- No hay `foundation/persistence/` ni `dependencies.py`: los jobs y los
  mapeos de seudónimos viven en memoria (`ingestion/`).
- El servicio de sesiones está en su propio archivo
  (`domain/session_estimation_service.py`); el curso lo une a
  `estimation_service.py`.

## Sesión 9: el pipeline RAG y la capa `api`

Los routers de RAG (`search`, `retrieval`, `rag_estimate`) importan de
`generation.rag` sin pasar por `domain`. Es una excepción a propósito: el
caso de uso ya es el orquestador `generation/rag/pipeline.py`, y un servicio
en `domain` solo lo reenviaría. Si el RAG llega a mezclarse con reglas del
estimador del CAG (sesiones, memoria del proyecto), ese caso de uso combinado
va en `domain`.

```
transcripción → guardrail → query_reformulator → retriever ─┬→ soft-fail («insufficient»)
                                                            └→ context_assembler → generator + validation
```

La seguridad del servicio (API keys, rate limiting) vive en `api`, porque es
transporte. La idempotencia vive en `generation/rag/idempotency.py`, porque
guarda respuestas del pipeline en Postgres.
