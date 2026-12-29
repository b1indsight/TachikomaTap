-- Encode the Rust tokens as ASCII words so the simple parser also works in
-- a C-locale database and cannot re-segment numeric or mixed-script terms.
CREATE FUNCTION lexemes(terms text[]) RETURNS text
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT coalesce(string_agg('t' || encode(convert_to(term, 'UTF8'), 'hex'), ' ' ORDER BY i), '')
    FROM unnest(terms) WITH ORDINALITY AS t(term, i)
$$;

ALTER TABLE passages
    ADD lexical_tokens text GENERATED ALWAYS AS (lexemes(tokens)) STORED,
    ADD dense vector(768) GENERATED ALWAYS AS (embedding::vector(768)) STORED;
ALTER TABLE passages
    ALTER model SET NOT NULL,
    ADD FOREIGN KEY (model) REFERENCES memory_schema(checkpoint),
    ADD CHECK (abs(vector_norm(dense) - 1) < 0.001);
CREATE INDEX passages_ip ON passages USING hnsw(dense vector_ip_ops);
CREATE INDEX passages_bm25 ON passages USING bm25(lexical_tokens) WITH (text_config='simple');
UPDATE memory_schema SET version = 2;
