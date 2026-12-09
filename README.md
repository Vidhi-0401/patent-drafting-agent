# Patent drafting agent with an eval harness

An agent that turns an invention disclosure into a draft patent (one independent claim, dependent claims and a
supporting description), plus the evaluation harness used to measure it. The harness comes first: every agent
improvement is measured against a no-tools baseline on real patents.

**Status:** data, deterministic checkers, the baseline and the breadth judge are built. The agent loop (tools,
checker-driven revision) and the UI are not. Design decisions and what failed are in [DESIGN.md](DESIGN.md).

## Results so far

Baseline (`baseline_v1`: one prompt, no tools), **dev set, n = 30** (95% bootstrap intervals over patents):

| Metric | Result |
|---|---|
| Antecedent errors / claim | 0.185 [0.085, 0.325] |
| % claims with at least one antecedent error | 13.4% [7.5%, 20.9%] |
| % claim terms supported by the description (strict / lenient) | 79.2% / 91.4% |
| Dependent claims / patent (target 5-8) | 6.9 |
| Cost / patent (estimated list price) | $0.0042 |
| Latency / patent (mean) | 10.8 s |

Read these with the caveat in DESIGN.md section 4: the antecedent checker flags 17.0% of *human, examiner-allowed*
claims, so the baseline is already inside its noise floor. The held-out test set (166 patents) has not been run.

## What is in the repo

```
agent/
  llm.py                 LLM wrapper: Postgres response cache, retry/backoff on 429/5xx, throttling, latency + tokens
checkers/
  antecedent.py          Deterministic antecedent-basis checker (spaCy). Each improvement is a named switch.
evals/
  load_data.py           Load ~200 granted A61B patents from HUPD into Postgres; parse claims and their parents
  make_disclosures.py    Generate a synthetic invention disclosure per patent (never sees the claims)
  check_leakage.py       8-word overlap of abstracts/disclosures with the reference claim; sets claim_like_abstract
  make_splits.py         Seeded, stratified dev (30) / held-out test (166) split
  stress_checker.py      Run the checker over all real claims: false-positive rate, ablation table, planted errors
  metrics.py             Deterministic metrics: antecedent errors, term support, dependency errors, claim counts
  baseline.py            Baseline: one prompt, no tools -> claims + description; writes runs/steps rows
  judge.py               Breadth judge: element coverage of the real claim and extra limitations (LLM, 3 calls)
  label.py               Export dev outputs to a CSV for hand labelling (contains no judge output)
  agreement.py           Cohen's kappa between your hand labels and the judge
  report.py              Results table: all patents / clean subset / claim_like_abstract slice, with n
  labels/                Hand-labelling CSVs
db/
  schema.sql             Postgres schema: patents, claims, runs, steps, llm_cache
  migrations/            Incremental changes, also appended to schema.sql
tests/                   pytest suite (checker, loader, disclosures, leakage, baseline/metrics, judge/kappa)
docker-compose.yml       Postgres 16
requirements.txt
DESIGN.md                What was built, the numbers, what failed and why
test_interactions.py     Smoke test for the Gemini API connection
```

## Setup

Requires Python 3.12+ and Docker.

```bash
python -m venv .venv
.venv\Scripts\activate                     # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
docker compose up -d                       # Postgres on localhost:5432
```

Create a `.env` (it is git-ignored):

```
LLM_API_KEY=...                            # an OpenAI-compatible endpoint; Gemini by default
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.5-flash-lite            # generator
DATABASE_URL=postgresql+psycopg://patent:patent@localhost:5432/patent_agent
# optional: JUDGE_MODEL (default gemini-3.5-flash), LLM_MIN_INTERVAL (seconds between calls),
#           LLM_PRICE_IN_PER_M / LLM_PRICE_OUT_PER_M (USD per million tokens, for the cost estimate)
```

## Reproduce

```bash
python -m evals.load_data --reset          # 196 patents, ~3.4k claims (downloads a 388 MB HUPD sample)
python -m evals.make_disclosures --limit 50   # repeat until done; resumable; --salt bypasses cached failures
python -m evals.check_leakage              # flags claim_like_abstract patents
python -m evals.make_splits                # dev 30 / test 166; refuses to change an existing split
python -m evals.stress_checker --ablate --plant    # checker false-positive rate on real claims
python -m evals.baseline --split dev       # baseline on the dev set
python -m evals.judge --split dev          # breadth judge on the dev outputs
python -m evals.label                      # writes evals/labels/dev_to_label.csv: label it by hand
python -m evals.agreement                  # kappa: your labels vs the judge (after saving dev_labeled.csv)
python -m evals.report --split dev         # results table
pytest -q
```

The test split is guarded: `evals.baseline` and `evals.judge` refuse `--split test` without `--allow-test`.

## Data

HUPD (Harvard USPTO Patent Dataset), January 2016 sample, CPC A61B, 196 patents. The claims are those of the
*published application*, not the final granted text. The reference claim is the first independent claim.
