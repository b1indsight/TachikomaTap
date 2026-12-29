INSERT INTO passages (document_id, position, heading_path, overlap_prefix_len,
                      content, metadata, tokens, embedding, model,
                      parent_order, parent_id, parent_title, start_byte, end_byte, joiner)
SELECT $1, i, heading_path, overlap_prefix_len, content, metadata, tokens, vector, $3,
       parent_order, CASE WHEN parent_order=0 THEN $1
         ELSE md5($1::uuid::text || ':' || parent_order)::uuid END,
       CASE WHEN $4 THEN $5 ELSE heading_path END, start_byte, end_byte,
       CASE WHEN $4 AND overlap_prefix_len=0 THEN chr(10) ELSE '' END
FROM ROWS FROM(jsonb_to_recordset($2) AS
    (heading_path text, overlap_prefix_len integer, content text, metadata jsonb,
     tokens text[], vector real[], parent_order integer, start_byte bigint, end_byte bigint))
WITH ORDINALITY AS batch(heading_path, overlap_prefix_len, content, metadata,
                         tokens, vector, parent_order, start_byte, end_byte, i)
