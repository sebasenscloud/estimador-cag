from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Formato LiteLLM: "<proveedor>/<modelo>", ej. "openai/gpt-4o-mini".
    llm_model: str = "anthropic/claude-haiku-4-5"
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    llm_max_retries: int = 3
    app_env: str = "development"
    log_level: str = "info"
    max_tokens: int = 16000
    cache_max_entries: int = 128
    # Input guardrail: moderación de OpenAI (necesita OPENAI_API_KEY; si falta, se salta).
    moderation_enabled: bool = True
    moderation_model: str = "omni-moderation-latest"
    # Output guardrail: proyectos más largos que esto se consideran fuera de scope.
    scope_max_weeks: int = 104
    # v2 agrega el bloque <audience>; v3 suma <critic_feedback> para el modo
    # Actor-Critic-Boss (sin feedback renderiza igual que v2).
    prompt_version: str = "v3"
    # Actor-Critic-Boss: modelo del crítico (vacío = LLM_MODEL) y rondas máximas
    # (cada ronda = 1 llamada del actor + 1 del crítico).
    critic_model: str | None = None
    boss_max_iterations: int = 3
    # Tier dinámico: términos técnicos distintos para pasar a "developer" y
    # tamaño de equipo para pasar a "pm".
    tier_technical_terms: int = 2
    # Equipo chico (<= 2) pasa a "pm" (regla low_budget_pm del curso).
    tier_small_team_size: int = 2
    # Sesiones: turnos (user + assistant) que conserva la ventana deslizante.
    session_max_turns: int = 6
    # Anclas: heuristic (8 reglas, sin LLM) o llm (clasificador, una llamada más).
    anchor_detection_mode: str = "heuristic"
    # Turnos anclados que se conservan fuera de la ventana (los más viejos salen).
    max_anchors: int = 5
    # Resumen acumulado: modelo para resumir (vacío = LLM_MODEL; conviene uno barato)
    # y largo máximo que se le pide.
    summary_model: str | None = None
    summary_max_chars: int = 1500
    # Adjuntos. ATTACHMENT_STRATEGY: auto (el router elige por documento),
    # local_text (siempre camino B) o multimodal (PDFs siempre por el camino A).
    attachment_strategy: str = "auto"
    # Camino A: inline (base64 en el mensaje) o files_api (subida al proveedor).
    attachment_multimodal_mode: str = "inline"
    # Umbrales del router para PDFs.
    attachment_min_chars_per_page: int = 100
    attachment_image_heavy_per_page: float = 1.0
    attachment_visual_max_chars_per_page: int = 800
    attachment_large_pdf_pages: int = 30
    attachment_max_files: int = 5
    attachment_max_bytes: int = 10 * 1024 * 1024
    attachment_max_chars: int = 20_000
    # Sesión 6 · ingesta: catálogo de fuentes (YAML) y raíz de los datos.
    catalog_path: str = "data/catalog/catalog.yaml"
    ingestion_data_root: str = "data/seed"
    # Sesión 6 · PII: modelo de spaCy que usa Presidio (en español: sin él no
    # detecta nombres hispanos), locale de Faker para los seudónimos y salt del
    # HMAC que identifica cada valor original. Rotar el salt invalida todos los
    # mapeos. CAMBIARLO EN PRODUCCIÓN.
    presidio_spacy_model: str = "es_core_news_md"
    pseudonym_faker_locale: str = "es_ES"
    pseudonym_hash_salt: str = "change-me-in-prod"
    # Sesión 7 · estrategias de chunking que llaman al LLM (vacío = LLM_MODEL).
    # El curso usa gpt-4o-mini y claude-sonnet-4-5; por defecto usamos Haiku.
    propositional_chunker_model: str | None = None
    contextual_chunker_model: str | None = None
    # Sesión 8 · Postgres + pgvector (docker compose up -d postgres). Driver
    # asyncpg: el async oficial recomendado por SQLAlchemy 2.0.
    # Sesión 8 · búsqueda vectorial. Valores probados con pgvector-health se
    # aplican acá (ver README, "Dónde se aplica cada parámetro"):
    # - hnsw_ef_search: candidatos que explora HNSW en cada búsqueda (vacío =
    #   default de pgvector, 40). Se fija en cada conexión de la app.
    # - rag_search_precision: "vector" usa el índice de precisión completa;
    #   "halfvec" ordena por embedding::halfvec(1536) y usa el índice halfvec
    #   (la mitad de tamaño). Sin ese índice, igual funciona (sequential scan).
    hnsw_ef_search: int | None = None
    rag_search_precision: Literal["vector", "halfvec"] = "vector"
    database_url: str = (
        "postgresql+asyncpg://estimator:estimator@localhost:5432/estimator"
    )
    # Sesión 9 · reformulador: modelo que convierte la transcripción en el brief
    # (vacío = LLM_MODEL). Conviene uno barato y rápido: es una extracción.
    reformulation_model: str | None = None
    # Sesión 9 · retriever. Cuántos chunks pide (top-k) y distancia coseno máxima
    # para considerarlos relevantes (estricta: pasa si distance < umbral). Si
    # nada pasa el umbral: lista vacía + low_confidence (soft-fail). Valores
    # calibrados con scripts/calibrate_threshold_s09.py (ver README).
    rag_top_k: int = 10
    rag_distance_threshold: float = 0.6
    # Sesión 9 · augmentation: tokens máximos del bloque de contexto (se recortan
    # chunks enteros, del menos relevante) y orden de las fuentes: relevance (el
    # más relevante primero) o u_pattern (alterna principio y final, contra
    # «lost in the middle» cuando K crece).
    # Sesión 9 · generación: modelo del generador RAG (vacío = LLM_MODEL). Es la
    # tarea más difícil del pipeline (sintetizar fuentes y decidir cuándo no
    # estimar): si hay presupuesto, conviene uno más capaz que el reformulador.
    generation_model: str | None = None
    # Tope de tokens de salida del generador RAG. Independiente de MAX_TOKENS
    # (el CAG): una estimación por módulos y tareas con citas es más larga.
    rag_generation_max_tokens: int = 8000
    rag_max_context_tokens: int = 16384
    rag_context_order: Literal["relevance", "u_pattern"] = "relevance"
    # Sesión 9 · capa de datos como servicio. Una key por router: quien puede
    # buscar no puede estimar (y al revés). Sin key configurada, el router
    # responde 503: cerrado por defecto, nunca abierto por olvido.
    retrieval_api_key: str | None = None
    estimate_api_key: str | None = None
    # Límites por API key (sintaxis de slowapi/limits). La estimación es lo más
    # caro: cada llamada son 2 o 3 llamadas al LLM.
    rate_limit_enabled: bool = True
    rate_limit_retrieval: str = "120/minute"
    rate_limit_estimate: str = "10/minute"
    rate_limit_stages: str = "30/minute"
    # Cuánto se recuerda una Idempotency-Key (el mismo pedido no se paga dos veces).
    idempotency_ttl_hours: int = 24
    estimator_api_url: str = "http://127.0.0.1:8000"
    estimator_api_timeout: float = 300.0

    @field_validator("hnsw_ef_search", mode="before")
    @classmethod
    def empty_means_pgvector_default(cls, value):
        """HNSW_EF_SEARCH= (vacío) → None: se usa el default de pgvector (40)."""
        return None if value in ("", None) else value


settings = Settings()
