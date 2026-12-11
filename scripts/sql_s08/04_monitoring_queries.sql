-- ============================================================
-- Sesión 8 · bloque 5.1
-- Monitoreo del estado de los índices de chunks
-- ============================================================
--
-- Las consultas para llevarse a producción. La primera es LA consulta de
-- referencia: correrla cada vez que algo esté "inexplicablemente lento".
--
--   docker compose exec -T postgres psql -U estimator -d estimator \
--     < scripts/sql_s08/04_monitoring_queries.sql

-- 1. Estado de todos los índices de chunks (la consulta de referencia).
--   · scans     → cuántas veces se usó el índice (idx_scan).
--   · last_used → cuándo fue la última vez (Postgres 16+).
--   · size      → cuánto ocupa.
-- Un índice vectorial con scans = 0 después de servir búsquedas semánticas
-- no se está usando: operador desalineado (bloque 2) o random_page_cost alto
-- con los vectores en TOAST (bloque 2).
SELECT
    indexrelname AS index_name,
    idx_scan AS scans,
    last_idx_scan AS last_used,
    pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes
WHERE relname = 'chunks'
ORDER BY idx_scan DESC;

-- 2. Actividad de la tabla: filas vivas contra muertas y cuándo se
-- recalcularon las estadísticas. Muchas filas muertas → toca VACUUM;
-- last_analyze viejo después de una carga grande → toca ANALYZE.
SELECT
    relname,
    n_live_tup AS live_rows,
    n_dead_tup AS dead_rows,
    last_analyze,
    last_autoanalyze,
    last_vacuum,
    last_autovacuum
FROM pg_stat_user_tables
WHERE relname = 'chunks';

-- 3. Operator class de cada índice vectorial: tiene que coincidir con el
-- operador de las consultas (<=> ↔ *_cosine_ops). Si un índice tiene
-- scans = 0, empezar por acá.
SELECT
    i.indexrelname AS index_name,
    op.opcname AS operator_class,
    pg_get_indexdef(i.indexrelid) AS definition
FROM pg_stat_user_indexes i
JOIN pg_index pgi ON pgi.indexrelid = i.indexrelid
JOIN pg_opclass op ON op.oid = ANY (pgi.indclass::oid[])
WHERE i.relname = 'chunks'
  AND (op.opcname LIKE 'vector%' OR op.opcname LIKE 'halfvec%');

-- 4. (Propio) Índices inválidos: un CREATE INDEX / REINDEX CONCURRENTLY que
-- se cortó a la mitad deja un índice INVALID, que ocupa espacio, se mantiene
-- en cada escritura y el planificador NO usa. Se borra con DROP INDEX y se
-- vuelve a crear. Esperado: ninguna fila.
SELECT c.relname AS invalid_index
FROM pg_index i
JOIN pg_class c ON c.oid = i.indexrelid
WHERE i.indrelid = 'chunks'::regclass
  AND NOT i.indisvalid;

-- 5. (Propio) Tabla contra TOAST: los vectores de 1536 dimensiones (~6 KB)
-- viven en TOAST, fuera de la tabla. Si TOAST es mucho más grande que la
-- tabla, el planificador subestima el sequential scan; por eso
-- random_page_cost = 1.1 en docker-compose.yml (bloque 2).
SELECT
    pg_size_pretty(pg_relation_size('chunks')) AS table_size,
    pg_size_pretty(pg_total_relation_size('chunks')
                   - pg_relation_size('chunks')
                   - pg_indexes_size('chunks')) AS toast_size,
    pg_size_pretty(pg_indexes_size('chunks')) AS indexes_size,
    current_setting('random_page_cost') AS random_page_cost;

-- Complementos fuera de psql (mencionados, no demostrados):
--   · pg_stat_statements → ranking de consultas por tiempo acumulado.
--   · Los logs estructurados del servicio (structlog): el evento
--     rag_search_done lleva search_time_ms (incluye el embedding de la
--     consulta) para correlacionar picos de latencia de punta a punta con
--     los planes de acá.
--   · La salud del grafo (nodos inalcanzables, recall): 06_reachability.sql
--     o la herramienta pgvector-health.
