-- ============================================================
-- Sesión 8 · vivo · bloque 4.1
-- Índice halfvec en paralelo al vector original
-- ============================================================
--
-- halfvec guarda cada componente en 16 bits (media precisión) en lugar de 32.
-- La columna embedding NO cambia (sigue siendo vector(1536), precisión completa
-- en la tabla): solo el ÍNDICE se construye sobre la expresión casteada.
-- Resultado esperado: un índice ~50% más chico que, con embeddings
-- normalizados como los de OpenAI, devuelve resultados indistinguibles.
--
-- Basado en scripts/sql_s08/03_create_halfvec.sql del curso.

-- El tamaño del índice vector actual, como referencia.
SELECT pg_size_pretty(pg_relation_size('chunks_embedding_idx')) AS vector_index_size;

-- Dos detalles:
--   · doble paréntesis: es un índice de EXPRESIÓN, no de columna;
--   · halfvec_cosine_ops: la operator class tiene que ser la de halfvec.
-- Y la consecuencia: solo lo usan consultas que ordenen por LA MISMA expresión
-- casteada. `ORDER BY embedding <=> ...` (sin cast) NO lo usa.
\timing on
CREATE INDEX chunks_embedding_halfvec_idx
ON chunks
USING hnsw ((embedding::halfvec(1536)) halfvec_cosine_ops)
WITH (m = 16, ef_construction = 128);
\timing off

-- Los dos índices lado a lado: el halfvec debería ocupar la mitad.
SELECT indexrelname, pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes
WHERE relname = 'chunks' AND indexrelname LIKE '%embedding%';

-- Verificación: con la expresión casteada, el plan tiene que decir
-- "Index Scan using chunks_embedding_halfvec_idx".
EXPLAIN ANALYZE
SELECT id, chunk_type
FROM chunks
ORDER BY (embedding::halfvec(1536)) <=> (SELECT embedding::halfvec(1536) FROM chunks ORDER BY id LIMIT 1)
LIMIT 5;
