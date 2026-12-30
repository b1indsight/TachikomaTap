INSERT INTO passages (document_id, position, heading_path, overlap_prefix_len,
                      content, metadata, tokens, embedding, model,
                      parent_order, parent_id, parent_title, start_byte, end_byte, joiner, suffix,
                      modality, asset_namespace, asset_id, media_caption)
SELECT $1, i, heading_path, overlap_prefix_len, content, metadata, tokens, vector, $3,
       parent_order, CASE WHEN parent_order=0 THEN $1
         ELSE md5($1::uuid::text || ':' || parent_order)::uuid END,
       parent_title, CASE WHEN original IS NULL THEN start_byte END,
       CASE WHEN original IS NULL THEN end_byte END, joiner, suffix,
       CASE WHEN original IS NULL THEN 'text' ELSE a.modality END, a.namespace, a.asset_id,
       CASE WHEN original IS NOT NULL THEN content END
FROM ROWS FROM(jsonb_to_recordset($2) AS
    (heading_path text, overlap_prefix_len integer, content text, metadata jsonb,
     tokens text[], vector real[], parent_order integer, start_byte bigint, end_byte bigint,
     parent_title text, joiner text, suffix text, original jsonb))
WITH ORDINALITY AS batch(heading_path, overlap_prefix_len, content, metadata,
                         tokens, vector, parent_order, start_byte, end_byte, parent_title, joiner, suffix, original, i)
LEFT JOIN media_assets a ON a.namespace=$4 AND a.sha256=right(original->>'uri',64)
    AND a.storage_uri=original->>'uri' AND a.mime_type=original->>'mime_type'
    AND a.byte_size=(original->>'bytes')::bigint
