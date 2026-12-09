CREATE TABLE patents (
  id           TEXT PRIMARY KEY,          -- patent number
  cpc_class    TEXT,
  title        TEXT,
  abstract     TEXT,
  background   TEXT,
  disclosure   TEXT                       -- synthetic, LLM-written
);

CREATE TABLE claims (
  id         SERIAL PRIMARY KEY,
  patent_id  TEXT REFERENCES patents(id),
  number     INT,
  text       TEXT,
  parent     INT                          -- NULL = independent
);

CREATE TABLE runs (
  id          SERIAL PRIMARY KEY,
  patent_id   TEXT REFERENCES patents(id),
  variant     TEXT,                       -- 'baseline', 'agent_v1', ...
  model       TEXT,
  metrics     JSONB,
  cost_usd    NUMERIC,
  latency_s   NUMERIC,
  created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE steps (
  id          SERIAL PRIMARY KEY,
  run_id      INT REFERENCES runs(id),
  idx         INT,
  kind        TEXT,                       -- 'llm_call', 'tool_call'
  name        TEXT,
  input       JSONB,
  output      JSONB,
  tokens_in   INT,
  tokens_out  INT
);
ALTER TABLE patents ADD COLUMN IF NOT EXISTS disclosure_model TEXT;
ALTER TABLE patents ADD COLUMN IF NOT EXISTS disclosure_prompt_version TEXT;

CREATE TABLE IF NOT EXISTS llm_cache (
  key         TEXT PRIMARY KEY,           -- sha256(model, system, user, params)
  model       TEXT NOT NULL,
  response    TEXT NOT NULL,
  tokens_in   INT,
  tokens_out  INT,
  created_at  TIMESTAMPTZ DEFAULT now()
);
ALTER TABLE patents ADD COLUMN IF NOT EXISTS claim_like_abstract BOOLEAN;
ALTER TABLE patents ADD COLUMN IF NOT EXISTS split TEXT;            -- 'dev' | 'test'
ALTER TABLE llm_cache ADD COLUMN IF NOT EXISTS latency_s NUMERIC;   -- latency of the original call
CREATE INDEX IF NOT EXISTS runs_variant_idx ON runs (variant, patent_id);
