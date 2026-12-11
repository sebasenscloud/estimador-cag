-- ============================================================
-- Sesión 8 · bloque 5.2
-- Ciclo de mantenimiento: ANALYZE, VACUUM, REINDEX CONCURRENTLY
-- ============================================================
--
-- Contexto: se acaban de insertar ~100 chunks sintéticos para simular que el
-- corpus crece:
--
--   uv run python -m scripts.insert_synthetic_chunks_s08 100 --seed 85
--
-- Ahora toca el ciclo que mantiene sana la base vectorial en producción:
--
--   docker compose exec -T postgres psql -U estimator -d estimator \
--     < scripts/sql_s08/05_maintenance_cycle.sql
--
-- OJO: VACUUM y REINDEX ... CONCURRENTLY no pueden correr dentro de una
-- transacción. psql en modo normal (autocommit) ejecuta el archivo sentencia
-- por sentencia, así que funciona; no envolverlo en BEGIN ... COMMIT.

\timing on

-- Estado previo: filas vivas/muertas y cuándo se actualizaron las
-- estadísticas. Después de la carga, last_analyze queda desfasado (salvo que
-- autovacuum ya haya pasado: lo dispara cuando cambia ~10% de la tabla).
SELECT n_live_tup, n_dead_tup, last_analyze, last_autoanalyze, last_vacuum
FROM pg_stat_user_tables
WHERE relname = 'chunks';

-- Paso 1 — ANALYZE: recalcula las estadísticas que usa el planificador
-- (cuántas filas hay, cómo se distribuyen los valores). Rápido y no
-- bloquea lecturas ni escrituras. Después de una carga grande, SIEMPRE: con
-- estadísticas viejas el planificador puede elegir mal (por ejemplo, un
-- sequential scan donde convenía el índice).
ANALYZE chunks;

-- last_analyze acaba de cambiar:
SELECT n_live_tup, n_dead_tup, last_analyze
FROM pg_stat_user_tables
WHERE relname = 'chunks';

-- Paso 2 — VACUUM ANALYZE: además de las estadísticas, recupera el espacio
-- de las filas muertas (las que dejan UPDATE y DELETE: Postgres no borra en
-- el lugar, marca la versión vieja como muerta). En esta tabla casi todo son
-- INSERT, así que hay poco que recuperar: lo importante es el hábito. VERBOSE
-- muestra qué hizo, incluido el paso por el índice HNSW.
VACUUM (VERBOSE, ANALYZE) chunks;

-- Paso 3 — REINDEX CONCURRENTLY: reconstruye el índice HNSW sin bloquear las
-- búsquedas. Por debajo: construye un índice nuevo en paralelo, espera a que
-- esté listo y lo intercambia con el viejo de forma atómica. Ocupa el doble
-- de espacio temporal y tarda más que un REINDEX normal, pero el servicio no
-- se entera. En producción: en una ventana de poco tráfico.
--
-- Por qué hace falta con HNSW: cada INSERT agrega el nodo al grafo existente
-- (no lo reconstruye) y cada DELETE deja huecos que VACUUM repara. Con muchos
-- cambios el grafo se degrada (peor recall, más latencia); reconstruirlo lo
-- deja como recién creado.
REINDEX INDEX CONCURRENTLY chunks_embedding_halfvec_idx;

-- El índice sigue activo después del intercambio. En Postgres 16,
-- REINDEX CONCURRENTLY conserva las estadísticas de uso: idx_scan NO vuelve
-- a cero, el contador pasa al índice nuevo.
SELECT
    indexrelname,
    pg_size_pretty(pg_relation_size(indexrelid)) AS size,
    idx_scan
FROM pg_stat_user_indexes
WHERE relname = 'chunks'
ORDER BY indexrelname;

-- Y sigue válido (si el REINDEX se cortaba, quedaba un *_ccnew INVALID):
SELECT c.relname AS invalid_index
FROM pg_index i
JOIN pg_class c ON c.oid = i.indexrelid
WHERE i.indrelid = 'chunks'::regclass
  AND NOT i.indisvalid;

-- Frecuencias orientativas en producción:
--   · ANALYZE  → lo dispara autovacuum solo; a mano después de cargas masivas.
--   · VACUUM   → autovacuum bien configurado (o semanal).
--   · REINDEX  → mensual, o cuando se ve degradación de recall o latencia
--                (el grafo HNSW se degrada con muchos UPDATE/DELETE).
