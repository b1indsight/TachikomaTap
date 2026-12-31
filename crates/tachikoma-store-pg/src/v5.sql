-- The catalog retains immutable originals. Only committed passage links
-- participate in retrieval. A live note or receipt may outlive the last link.
CREATE TABLE media_assets (
    asset_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    namespace text NOT NULL,
    sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    storage_uri text NOT NULL CHECK (storage_uri =
        'blob:sha256:' || encode(sha256(convert_to(namespace, 'UTF8')), 'hex') || '-' || sha256),
    modality text NOT NULL CHECK (modality IN ('image','audio','video')),
    mime_type text NOT NULL CHECK (split_part(mime_type,'/',1) = modality),
    byte_size bigint NOT NULL CHECK (byte_size > 0),
    width integer,
    height integer,
    duration_ms integer,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (namespace, sha256),
    UNIQUE (namespace, asset_id, modality)
);

-- Both composite keys share the scope. Historical text needs no backfill.
ALTER TABLE documents ADD UNIQUE(document_id, namespace);
ALTER TABLE passages
    ADD modality text NOT NULL DEFAULT 'text',
    ADD asset_namespace text,
    ADD asset_id uuid,
    ADD media_caption text,
    ADD CHECK (media_caption IS NOT DISTINCT FROM
        CASE WHEN asset_id IS NOT NULL THEN content END),
    ADD FOREIGN KEY (document_id,asset_namespace)
        REFERENCES documents(document_id,namespace) ON DELETE CASCADE,
    ADD FOREIGN KEY (asset_namespace,asset_id,modality)
        REFERENCES media_assets(namespace,asset_id,modality),
    ADD CHECK ((modality='text' AND asset_namespace IS NULL AND asset_id IS NULL)
        OR (modality<>'text' AND asset_namespace IS NOT NULL AND asset_id IS NOT NULL
            AND embedding IS NOT NULL AND start_byte IS NULL AND end_byte IS NULL));
CREATE INDEX passages_asset ON passages(asset_id) WHERE asset_id IS NOT NULL;
UPDATE memory_schema SET version=5;
