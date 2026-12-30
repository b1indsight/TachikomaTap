ALTER TABLE documents ADD source_kind text NOT NULL DEFAULT 'direct_save'
    CHECK (source_kind IN ('direct_save', 'blackboard_summary'));
ALTER TABLE jobs
    ADD job_kind text NOT NULL DEFAULT 'direct_ingest'
        CHECK (job_kind IN ('direct_ingest', 'blackboard_consolidate')),
    ADD sources jsonb,
    ADD retry_at timestamptz;
UPDATE memory_schema SET version=4;
