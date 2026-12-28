-- Score within the caller's filtered corpus. Each unique term contributes
-- once per matching passage with BM25 k1 = 1.2 and b = 0.75.
WITH corpus AS (
    SELECT document_id, source_id, content, tokens, cardinality(tokens) AS length
    FROM documents
    WHERE namespace = $1 AND content IS NOT NULL AND metadata @> $2
), stats AS (
    SELECT count(*) AS n, avg(length)::float8 AS avg_length FROM corpus
), frequencies AS (
    SELECT document_id, length,
           length - cardinality(array_remove(tokens, term)) AS tf,
           count(*) OVER (PARTITION BY term) AS df
    FROM corpus CROSS JOIN unnest($3::text[]) AS terms(term)
    WHERE term = ANY(tokens)
), scores AS (
    SELECT document_id,
           sum(ln(1.0 + (n - df + 0.5) / (df + 0.5)) *
               tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avg_length))) AS score
    FROM frequencies CROSS JOIN stats
    GROUP BY document_id
)
SELECT document_id, source_id, content, score
FROM scores JOIN corpus USING (document_id)
ORDER BY score DESC, source_id
LIMIT $4
