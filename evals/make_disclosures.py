"""Generate a synthetic invention disclosure for each patent -> patents.disclosure.

The model sees ONLY title, abstract and background. It never sees the claims
(build_prompt() takes just those three fields, and load_patents() selects only those
columns), so the real claims remain a clean reference for the evals.

Resumable: patents that already have a disclosure are skipped. Responses are cached
in Postgres (llm_cache). Each row records the model and PROMPT_VERSION.

Usage: python -m evals.make_disclosures [--limit N]
"""

import argparse
import os
import re
import sys

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from agent.llm import LLM

PROMPT_VERSION = "disclosure-v1"

SYSTEM = (
    "You are an inventor writing an internal invention disclosure for your company's patent attorney. "
    "You write in plain, natural inventor language, not legal language."
)

USER_TEMPLATE = """Write an invention disclosure (roughly 500-800 words, about 1-2 pages) for the invention described below.

Cover, with short plain headings:
1. The problem we were trying to solve
2. Our solution (the core idea, in your own words)
3. How it works (components, what each does, how they interact, the sequence of operation)
4. Variations and alternatives we considered

Rules:
- Plain inventor language. Do NOT use patent-claim language: avoid "comprising", "wherein", "said", "whereby", "configured to" boilerplate, and never mention claims.
- Do not number or format anything as claims.
- Only describe things reasonably supported by the material below; you may elaborate sensibly on how it works and give plausible variations, but do not invent specific numbers or results.

TITLE: {title}

ABSTRACT: {abstract}

BACKGROUND: {background}
"""

BANNED = re.compile(r"\b(comprising|wherein|whereby|said|claims?)\b", re.I)
MAX_BACKGROUND_CHARS = 6000


def build_prompt(title: str, abstract: str, background: str) -> tuple[str, str]:
    """Only these three fields may reach the model. Never add claim text here."""
    return SYSTEM, USER_TEMPLATE.format(
        title=title.strip(), abstract=abstract.strip(), background=background.strip()[:MAX_BACKGROUND_CHARS]
    )


# Deliberately selects no claim data.
PENDING_SQL = (
    "SELECT id, title, abstract, background FROM patents "
    "WHERE disclosure IS NULL OR disclosure = '' ORDER BY id"
)


def violations(disclosure: str) -> list[str]:
    return sorted({m.group(1).lower() for m in BANNED.finditer(disclosure)})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    load_dotenv()
    engine = create_engine(os.environ["DATABASE_URL"])
    llm = LLM(engine)
    with engine.connect() as c:
        pending = c.execute(text(PENDING_SQL)).all()
    if a.limit:
        pending = pending[: a.limit]
    print(f"{len(pending)} patents to process (model={llm.model}, prompt={PROMPT_VERSION})")

    done = skipped = tok_in = tok_out = 0
    for i, (pid, title, abstract, background) in enumerate(pending, 1):
        system, user = build_prompt(title, abstract, background)
        text_out = None
        for attempt in range(3):
            r = llm.complete(system, user, salt=f"try{attempt}" if attempt else "")
            tok_in += r.tokens_in or 0
            tok_out += r.tokens_out or 0
            bad = violations(r.text)
            if not bad:
                text_out = r.text
                break
            print(f"  {pid}: banned words {bad}; regenerating")
        if text_out is None:
            print(f"[{i}/{len(pending)}] {pid}: SKIPPED (kept using claim language)")
            skipped += 1
            continue
        with engine.begin() as c:
            c.execute(
                text(
                    "UPDATE patents SET disclosure = :d, disclosure_model = :m, disclosure_prompt_version = :v "
                    "WHERE id = :id"
                ),
                dict(d=text_out, m=llm.model, v=PROMPT_VERSION, id=pid),
            )
        done += 1
        print(f"[{i}/{len(pending)}] {pid}: {len(text_out.split())} words{' (cached)' if r.cached else ''}")
    print(f"done={done} skipped={skipped} tokens_in={tok_in} tokens_out={tok_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
