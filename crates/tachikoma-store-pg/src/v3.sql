ALTER TABLE passages ADD suffix text NOT NULL DEFAULT '';
-- The old aggregate ignored the first separator. Now every joiner is a
-- literal prefix, including indentation before the first searchable child.
UPDATE passages SET joiner='' WHERE position=1 AND joiner<>'';
UPDATE memory_schema SET version=3;
