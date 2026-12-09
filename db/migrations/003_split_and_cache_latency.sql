ALTER TABLE patents ADD COLUMN IF NOT EXISTS split TEXT;            -- 'dev' | 'test'
ALTER TABLE llm_cache ADD COLUMN IF NOT EXISTS latency_s NUMERIC;   -- latency of the original call
CREATE INDEX IF NOT EXISTS runs_variant_idx ON runs (variant, patent_id);
