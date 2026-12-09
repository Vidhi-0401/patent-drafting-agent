"""Baseline: ONE prompt, no tools, no checker, no revision loop.

For each patent: disclosure -> {independent claim, 5-8 dependent claims, description} as structured (JSON)
output. Every later variant is measured against this.

Storage: one `runs` row per patent (variant = baseline_v1, metrics JSONB, cost, latency) and one `steps`
row per LLM call (tokens, the prompt, the raw output). The model sees ONLY the disclosure.

Usage:
    python -m evals.baseline --split dev            # dev set only (default)
    python -m evals.baseline --split test --allow-test   # held-out set: do this once, deliberately
Other flags: --limit N, --force (redo patents that already have a run), --variant NAME
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from pydantic import BaseModel, ValidationError  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402

from agent.llm import LLM  # noqa: E402
from evals.metrics import score_draft  # noqa: E402

VARIANT = "baseline_v1"
MAX_ATTEMPTS = 3

SYSTEM = (
    "You are an experienced patent attorney drafting a US patent application from an inventor's disclosure. "
    "You reply with a single JSON object and nothing else."
)

USER_TEMPLATE = """Draft a patent application from the invention disclosure below.

Produce:
- one independent claim (an apparatus, system or method claim, whichever fits the invention best)
- between 5 and 8 dependent claims
- a detailed description of roughly 800-1200 words that supports every term used in the claims

Claim rules:
- The independent claim is claim 1. The dependent claims are claims 2, 3, ... in the order you list them.
- Do not put claim numbers at the start of a claim.
- Each dependent claim starts with "The ... of claim N" (N = an earlier claim number) and adds a limitation.
- Each claim is a single sentence.
- Use correct antecedent basis: introduce each element with "a" or "an" before referring to it with "the".

Reply with JSON of exactly this shape:
{{"independent_claim": "...", "dependent_claims": ["...", "..."], "description": "..."}}

INVENTION DISCLOSURE:
{disclosure}
"""


class Draft(BaseModel):
    independent_claim: str
    dependent_claims: list[str]
    description: str


def build_prompt(disclosure: str) -> tuple[str, str]:
    """Only the disclosure reaches the model: never the real claims, abstract or background."""
    return SYSTEM, USER_TEMPLATE.format(disclosure=disclosure.strip())


def parse_draft(raw: str) -> Draft:
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)  # tolerate a markdown fence
    return Draft.model_validate(json.loads(s))


def _strip_number(claim: str) -> str:
    return re.sub(r"^\s*\d+\s*[.)]\s*", "", claim).strip()


def build_claims(d: Draft) -> dict[int, str]:
    claims = {1: _strip_number(d.independent_claim)}
    for i, c in enumerate(d.dependent_claims, start=2):
        claims[i] = _strip_number(c)
    return claims


def price() -> tuple[float, float]:
    # USD per million tokens. Defaults are third-party-reported list prices for gemini-3.5-flash-lite
    # (paid tier; output includes thinking tokens). The free tier actually costs $0. Override in the environment.
    return float(os.environ.get("LLM_PRICE_IN_PER_M", "0.30")), float(os.environ.get("LLM_PRICE_OUT_PER_M", "2.50"))


def run_one(llm: LLM, engine, pid: str, disclosure: str, variant: str, salt: str = "") -> dict:
    system, user = build_prompt(disclosure)
    steps, draft, last_err = [], None, None
    tok_in = tok_out = 0
    latency = 0.0
    for attempt in range(MAX_ATTEMPTS):
        r = llm.complete(system, user, max_tokens=8192, temperature=0.7, json_mode=True,
                         salt=salt + (f"try{attempt}" if attempt else ""))
        tok_in += r.tokens_in or 0
        tok_out += r.tokens_out or 0
        latency += r.latency_s or 0.0
        step = dict(idx=len(steps), kind="llm_call", name="baseline_draft", tokens_in=r.tokens_in,
                    tokens_out=r.tokens_out, output={"text": r.text, "cached": r.cached, "latency_s": r.latency_s})
        try:
            draft = parse_draft(r.text)
            steps.append(step)
            break
        except (json.JSONDecodeError, ValidationError) as e:
            last_err = f"{type(e).__name__}: {str(e)[:200]}"
            step["output"]["parse_error"] = last_err
            steps.append(step)
    p_in, p_out = price()
    cost = tok_in * p_in / 1e6 + tok_out * p_out / 1e6
    metrics: dict = {"prompt_version": VARIANT, "attempts": len(steps), "tokens_in": tok_in, "tokens_out": tok_out}
    if draft is None:
        metrics.update(failed=True, error=last_err)
    else:
        claims = build_claims(draft)
        metrics.update(failed=False, **score_draft(claims, draft.description))
    with engine.begin() as c:
        run_id = c.execute(
            text("INSERT INTO runs (patent_id, variant, model, metrics, cost_usd, latency_s) "
                 "VALUES (:p, :v, :m, CAST(:met AS JSONB), :c, :l) RETURNING id"),
            dict(p=pid, v=variant, m=llm.model, met=json.dumps(metrics), c=cost, l=latency),
        ).scalar()
        for s in steps:
            c.execute(
                text("INSERT INTO steps (run_id, idx, kind, name, input, output, tokens_in, tokens_out) "
                     "VALUES (:r, :i, :k, :n, CAST(:inp AS JSONB), CAST(:out AS JSONB), :ti, :to)"),
                dict(r=run_id, i=s["idx"], k=s["kind"], n=s["name"],
                     inp=json.dumps({"system": system, "user": user}) if s["idx"] == 0 else None,
                     out=json.dumps(s["output"]), ti=s["tokens_in"], to=s["tokens_out"]),
            )
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--allow-test", action="store_true", help="required to touch the held-out test set")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--variant", default=VARIANT)
    ap.add_argument("--force", action="store_true", help="delete and redo existing runs of this variant")
    ap.add_argument("--salt", default="")
    a = ap.parse_args()
    if a.split == "test" and not a.allow_test:
        print("The test split is held out. Pass --allow-test to run it (do this once, after dev iteration).")
        return 1

    load_dotenv()
    engine = create_engine(os.environ["DATABASE_URL"])
    llm = LLM(engine)
    with engine.begin() as c:
        if a.force:
            c.execute(text("DELETE FROM steps WHERE run_id IN (SELECT r.id FROM runs r JOIN patents p ON p.id = r.patent_id "
                           "WHERE r.variant = :v AND p.split = :s)"), dict(v=a.variant, s=a.split))
            c.execute(text("DELETE FROM runs WHERE variant = :v AND patent_id IN (SELECT id FROM patents WHERE split = :s)"),
                      dict(v=a.variant, s=a.split))
        rows = c.execute(
            text("SELECT id, disclosure FROM patents p WHERE split = :s AND disclosure IS NOT NULL "
                 "AND NOT EXISTS (SELECT 1 FROM runs r WHERE r.patent_id = p.id AND r.variant = :v) ORDER BY id"),
            dict(s=a.split, v=a.variant),
        ).all()
    if a.limit:
        rows = rows[: a.limit]
    print(f"{len(rows)} patents to run ({a.split}, variant={a.variant}, model={llm.model})")
    for i, (pid, disclosure) in enumerate(rows, 1):
        try:
            m = run_one(llm, engine, pid, disclosure, a.variant, a.salt)
        except RuntimeError as e:  # API kept failing: no run row is written, so a rerun resumes here
            print(f"[{i}/{len(rows)}] {pid}: API ERROR, will be retried on the next run ({e})")
            continue
        if m.get("failed"):
            print(f"[{i}/{len(rows)}] {pid}: FAILED ({m['error']})")
        else:
            print(f"[{i}/{len(rows)}] {pid}: claims={m['n_claims']} ante_err={m['antecedent_errors']} "
                  f"terms={m['terms_supported_strict']}/{m['terms_total']} tok={m['tokens_in']}+{m['tokens_out']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
