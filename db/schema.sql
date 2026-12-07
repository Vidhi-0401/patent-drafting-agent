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
