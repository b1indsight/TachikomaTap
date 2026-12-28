CREATE SCHEMA IF NOT EXISTS shakespeare_demo;
SET search_path TO shakespeare_demo;

-- One short passage is both parent and child. A new source reserves an ID
-- immediately but remains invisible to readers until its first successful job.
CREATE TABLE IF NOT EXISTS documents (
    document_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    namespace text NOT NULL,
    source_id text NOT NULL,
    title text,
    agent_id text,
    content text,
    metadata jsonb,
    tokens text[],
    UNIQUE (namespace, source_id)
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents,
    status text NOT NULL DEFAULT 'queued',
    attempt_count int NOT NULL DEFAULT 0,
    error text
);

-- The single daemon's queue lives in RAM. A restart cannot resume its payloads.
UPDATE jobs SET status = 'failed', error = 'daemon restarted during ingestion'
WHERE status IN ('queued', 'running');
