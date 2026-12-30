-- Bind the full citation object even before the first publication. The
-- conflict check sees the locked row, including a concurrent reservation.
WITH reserved AS (
    INSERT INTO documents (namespace, source_id, source_kind, metadata)
    VALUES ($1, $2, 'blackboard_summary', jsonb_build_object('sources', $3::jsonb))
    ON CONFLICT (namespace, source_id) DO UPDATE SET source_id = excluded.source_id
        WHERE documents.source_kind = excluded.source_kind
          AND documents.metadata->'sources' = $3
    RETURNING document_id, revision
), created AS (
    INSERT INTO jobs (document_id, owner_pid, owner_start, job_kind, sources)
    SELECT document_id, pid, backend_start, 'blackboard_consolidate', $3
    FROM reserved, pg_stat_activity
    WHERE pid=pg_backend_pid() AND revision IS NULL
    RETURNING job_id
)
-- An identical published snapshot already has a successful receipt.
SELECT job_id FROM created
UNION ALL
SELECT revision FROM reserved WHERE revision IS NOT NULL
