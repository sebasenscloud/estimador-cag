-- ============================================================
-- Sesión 8 · hallazgo propio del bloque 3
-- ¿El índice HNSW alcanza a cada chunk real?
-- ============================================================
--
-- Un índice sano devuelve cada vector como su propio vecino más cercano
-- (distancia 0). Si no, ese nodo es INALCANZABLE en el grafo: ninguna
-- búsqueda lo va a encontrar, por más que sea el mejor resultado.
--
-- Con 30.000 sintéticos casi duplicados (5 plantillas) y 60 chunks reales,
-- 39 reales eran inalcanzables con ef_search = 40 y 20 con 1000.

SET hnsw.ef_search = 40;
SELECT count(*) FILTER (WHERE found)     AS se_encuentran,
       count(*) FILTER (WHERE NOT found) AS inalcanzables
FROM (
  SELECT r.id = (SELECT c.id FROM chunks c ORDER BY c.embedding <=> r.embedding LIMIT 1) AS found
  FROM chunks r
  WHERE r.chunk_type = 'budget_component'
) t;
RESET hnsw.ef_search;
