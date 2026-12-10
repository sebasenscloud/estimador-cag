-- ============================================================
-- Sesión 8 · vivo · bloque 2.2
-- Construcción del índice HNSW principal con vector_cosine_ops
-- ============================================================
--
-- psql corre dentro del contenedor (no tiene este archivo montado):
--   docker compose exec -T postgres psql -U estimator -d estimator < scripts/sql_s08/01_create_hnsw.sql
-- o interactivo, pegando los bloques de a uno:
--   docker compose exec postgres psql -U estimator -d estimator
--
-- Basado en scripts/sql_s08/01_create_hnsw.sql del curso.

-- Estado actual: NO debería haber índice vectorial, solo los B-tree y el GIN.
SELECT indexrelname, pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes
WHERE relname = 'chunks';

-- Las tres decisiones del índice:
--   · m = 16              → conexiones por nodo del grafo. Default razonable
--                           para 1536 dimensiones; subirlo mejora el recall a
--                           costa de memoria y de tiempo de construcción.
--   · ef_construction=128 → candidatos que se evalúan al construir. Más que el
--                           default de pgvector (64): mejor grafo, build más lento.
--   · vector_cosine_ops   → operator class de COSENO. Tiene que coincidir con el
--                           operador <=> de las consultas; si no, Postgres ignora
--                           el índice EN SILENCIO (bloque 2.3).
\timing on
CREATE INDEX chunks_embedding_idx
ON chunks
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 128);
\timing off

-- El índice ya existe: compará su tamaño con el de la tabla. HNSW no es gratis.
SELECT indexrelname, pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes
WHERE relname = 'chunks';
SELECT pg_size_pretty(pg_table_size('chunks')) AS table_size;
