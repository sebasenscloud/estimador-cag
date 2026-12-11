-- ============================================================
-- Sesión 8 · vivo · bloque 2.3
-- El antipatrón silencioso: operador vs operator class
-- ============================================================
--
-- El índice está construido con vector_cosine_ops (operador <=>). Si una
-- consulta ordena por <-> (distancia L2), Postgres NO puede usar el índice...
-- y no avisa. Ni error ni warning: sequential scan. La única defensa es
-- EXPLAIN ANALYZE (o idx_scan en las estadísticas).
--
-- Como vector de consulta se usa el embedding de un chunk existente: el top-1
-- es ese mismo chunk a distancia 0 (buen sanity check).
--
-- Basado en scripts/sql_s08/02_test_antipatron.sql del curso.

-- Caso 1: operador ALINEADO con el índice (vector_cosine_ops + <=>).
-- Esperado: "Index Scan using chunks_embedding_idx".
EXPLAIN ANALYZE
SELECT id, chunk_type
FROM chunks
ORDER BY embedding <=> (SELECT embedding FROM chunks ORDER BY id LIMIT 1)
LIMIT 5;

-- Caso 2: operador DESALINEADO (índice de coseno, consulta con <-> de L2).
-- Esperado: "Seq Scan on chunks" + Sort. Mirá el "Execution Time" de los dos
-- casos: la diferencia es enorme y no hubo ningún error.
EXPLAIN ANALYZE
SELECT id, chunk_type
FROM chunks
ORDER BY embedding <-> (SELECT embedding FROM chunks ORDER BY id LIMIT 1)
LIMIT 5;

-- La otra forma de cazarlo: idx_scan sube con el caso 1 y NO con el caso 2.
-- Un índice vectorial con idx_scan = 0 en producción es casi siempre esto.
SELECT indexrelname, idx_scan, last_idx_scan
FROM pg_stat_user_indexes
WHERE relname = 'chunks';
