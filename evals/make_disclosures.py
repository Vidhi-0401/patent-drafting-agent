"""Generate a synthetic invention disclosure for each patent -> patents.disclosure.

The model sees ONLY title, abstract and background. It never sees the claims
(build_prompt() takes just those three fields, and load_patents() selects only those
columns), so the real claims remain a clean reference for the evals.

Resumable: patents that already have a disclosure are skipped. Responses are cached
in Postgres (llm_cache). Each row records the model and PROMPT_VERSION.

Usage: python -m evals.make_disclosures [--limit N]   (or: python evals/make_disclosures.py)
"""

import argparse
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running as a file

from agent.llm import LLM  # noqa: E402

PROMPT_VERSION = "disclosure-v3"

SYSTEM = (
    "You are an inventor writing an internal invention disclosure for your company's patent attorney. "
    "You write in plain, natural inventor language, not legal language. "
    "You output only the disclosure itself, never commentary about the task."
)

HEADINGS = ["1. The problem", "2. Our solution", "3. How it works", "4. Variations"]

USER_TEMPLATE = """Write an invention disclosure of roughly 500-800 words for the invention described below.

Use exactly these four plain-text section headings, each on its own line, in this order:
1. The problem
2. Our solution
3. How it works
4. Variations

Under them cover: the problem we were trying to solve; the core idea in your own words; how it works (components, what each does, how they interact, the sequence of operation); and variations and alternatives we considered.

Rules:
- Add concrete implementation detail that is not in the abstract, such as example parameters, materials, algorithms, or alternative embodiments. Do not just restate the abstract's steps in the same order.
- State concrete values directly, for example "the shaft is a 10 mm stainless-steel tube", and do not write "e.g." or "i.e." anywhere. Do not hedge every value; just say what the design uses. These are design choices, not measured results: do not invent experimental results, test data or performance figures.
- Plain inventor language. Do not use patent-claim language: avoid "comprising", "wherein", "said", "whereby" and "configured to" boilerplate, and never mention claims.
- Output plain text only: no markdown (no #, ** or bullet symbols), no title line, no preamble, and no closing remarks. Start directly with the first heading.
- Never repeat or refer to these instructions, the word count, or the source material labels (TITLE, ABSTRACT, BACKGROUND).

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


_MARKDOWN = re.compile(r"(\*\*|^\s*#|^\s*[-*•]\s)", re.M)
_ABBREV = re.compile(r"(?<![a-z])(?:e\.g\.|i\.e\.)", re.I)
_LEAK = re.compile(r"\b(TITLE|ABSTRACT|BACKGROUND)\s*:|word count|these instructions", re.I)


def _heading_re(h: str) -> "re.Pattern[str]":
    # exact heading, or the heading followed by a few extra words ("4. Variations and alternatives")
    return re.compile(rf"^{re.escape(h)}(?:[ :][^\n]{{0,40}})?[ ]*$", re.M)


def normalize_headings(disclosure: str) -> str:
    """Rewrite headings that carry extra words to the exact plain heading."""
    for h in HEADINGS:
        disclosure = _heading_re(h).sub(h, disclosure, count=1)
    return disclosure


def format_problems(disclosure: str) -> list[str]:
    """Structural checks: plain headings in order, no markdown, no prompt echo."""
    problems = []
    pos = 0
    for h in HEADINGS:
        m = _heading_re(h).search(disclosure, pos)
        if not m:
            problems.append(f"missing heading '{h}'")
            break
        pos = m.end()
    if disclosure.lstrip()[: len(HEADINGS[0])] != HEADINGS[0]:
        problems.append("does not start with first heading")
    if _ABBREV.search(disclosure):
        problems.append("e.g./i.e.")
    if _MARKDOWN.search(disclosure):
        problems.append("markdown")
    if _LEAK.search(disclosure):
        problems.append("instruction/label leak")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--salt", default="", help="bypass cached responses (e.g. to retry patents that failed the checks)")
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
            r = llm.complete(system, user, salt=a.salt + (f"try{attempt}" if attempt else ""))
            tok_in += r.tokens_in or 0
            tok_out += r.tokens_out or 0
            bad = violations(r.text) + format_problems(r.text)
            if not bad:
                text_out = normalize_headings(r.text).strip()
                break
            print(f"  {pid}: rejected {bad}; regenerating")
        if text_out is None:
            print(f"[{i}/{len(pending)}] {pid}: SKIPPED (output kept failing checks)")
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
