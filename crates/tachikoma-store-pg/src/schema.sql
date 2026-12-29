CREATE SCHEMA IF NOT EXISTS shakespeare_demo;
SET search_path TO shakespeare_demo;

-- Reserve the parent ID before ingestion. Only committed children are searchable.
CREATE TABLE IF NOT EXISTS documents (
    document_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    namespace text NOT NULL,
    source_id text NOT NULL,
    revision uuid,
    title text,
    agent_id text,
    metadata jsonb,
    UNIQUE (namespace, source_id)
);

CREATE TABLE IF NOT EXISTS passages (
    document_id uuid NOT NULL REFERENCES documents ON DELETE CASCADE,
    position integer NOT NULL,
    heading_path text NOT NULL,
    overlap_prefix_len integer NOT NULL CHECK (overlap_prefix_len >= 0),
    content text NOT NULL,
    metadata jsonb NOT NULL,
    tokens text[] NOT NULL,
    embedding real[] CHECK (cardinality(embedding) = 768),
    model text,
    PRIMARY KEY (document_id, position),
    CHECK ((embedding IS NULL) = (model IS NULL))
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents,
    status text NOT NULL DEFAULT 'queued',
    attempt_count int NOT NULL DEFAULT 0,
    passage_ids text[] NOT NULL DEFAULT '{}',
    embedding_count integer NOT NULL DEFAULT 0,
    error text
);

-- The single daemon's queue lives in RAM. A restart cannot resume its payloads.
UPDATE jobs SET status = 'failed', error = 'daemon restarted during ingestion'
WHERE status IN ('queued', 'running');
