ALTER TABLE documents
    ADD tags text[] NOT NULL DEFAULT '{}',
    ADD valid_from timestamptz NOT NULL DEFAULT now(),
    ADD valid_until timestamptz,
    ADD recorded_at timestamptz NOT NULL DEFAULT now(),
    ADD generation bigint NOT NULL DEFAULT 0,
    ADD CHECK (valid_from < valid_until);

CREATE INDEX documents_recorded ON documents(namespace, recorded_at DESC);
CREATE INDEX documents_metadata ON documents USING gin(metadata jsonb_path_ops);
CREATE INDEX documents_tags ON documents USING gin(tags);

-- Keep historical job receipts, including the original ID after deletion.
ALTER TABLE jobs DROP CONSTRAINT jobs_document_id_fkey,
    ADD generation bigint GENERATED ALWAYS AS IDENTITY,
    ADD owner_pid integer,
    ADD owner_start timestamptz;
CREATE INDEX jobs_document ON jobs(document_id);

ALTER TABLE passages
    ADD parent_order int NOT NULL DEFAULT 0,
    ADD parent_id uuid,
    ADD parent_title text,
    ADD start_byte bigint,
    ADD end_byte bigint,
    ADD joiner text NOT NULL DEFAULT '';
UPDATE passages p SET parent_id = p.document_id, parent_title = d.title,
    joiner = CASE WHEN overlap_prefix_len = 0 THEN chr(10) ELSE '' END
FROM documents d WHERE d.document_id = p.document_id;
ALTER TABLE passages ALTER parent_id SET NOT NULL, ALTER parent_title SET NOT NULL;
CREATE INDEX passages_parent ON passages(parent_id, position);
CREATE INDEX documents_revision ON documents(revision);

UPDATE memory_schema SET version = 1;
