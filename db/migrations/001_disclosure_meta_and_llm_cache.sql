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
