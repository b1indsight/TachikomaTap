-- Score within the caller's filtered corpus. Each unique term contributes
-- once per matching passage with BM25 k1 = 1.2 and b = 0.75.
WITH corpus AS (
    SELECT document_id, position, tokens, cardinality(tokens) AS length
    FROM documents d JOIN passages USING (document_id)
    WHERE namespace = $1 AND d.metadata @> $2
), stats AS (
    SELECT count(*) AS n, avg(length)::float8 AS avg_length FROM corpus
), frequencies AS (
    SELECT document_id, position, length, term,
           length - cardinality(array_remove(tokens, term)) AS tf,
           count(*) OVER (PARTITION BY term) AS df
    FROM corpus CROSS JOIN unnest($3::text[]) AS terms(term)
    WHERE term = ANY(tokens)
), scores AS (
    -- Fix the addition order so equal speeches stay tied across query plans.
    SELECT document_id, position,
           sum(ln(1.0 + (n - df + 0.5) / (df + 0.5)) *
               tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avg_length)) ORDER BY term) AS score
    FROM frequencies CROSS JOIN stats
    GROUP BY document_id, position
)
SELECT document_id, revision, source_id, position, heading_path, content, d.metadata || p.metadata AS provenance, score
FROM scores JOIN passages p USING (document_id, position)
JOIN documents d USING (document_id)
-- Keep the pre-limit order identical to RAG's bytewise source and numeric position.
ORDER BY score DESC, source_id COLLATE "C", position
LIMIT $4
