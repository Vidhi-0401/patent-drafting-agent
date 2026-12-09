"""Measure how much of the reference claim leaks into the abstract and the disclosure.

Metric: the share of 8-word sequences (lower-cased word 8-grams) in the text that also
appear in the reference claim. The reference claim is the lowest-numbered independent
claim (48 of the 196 patents have no claim numbered 1, so "claim 1" is not safe).

Patents whose ABSTRACT shares more than 50% of its 8-grams with the reference claim get
patents.claim_like_abstract = TRUE. Report eval results both with and without them.
This script only reads/writes the database, so it can run while generation is going.

Usage: python -m evals.check_leakage   (or: python evals/check_leakage.py)
"""

import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

N = 8
THRESHOLD = 0.5
BUCKETS = [(0.0, 0.0, "0%"), (0.0, 0.1, ">0-10%"), (0.1, 0.25, "10-25%"), (0.25, 0.5, "25-50%"), (0.5, 1.01, ">50%")]


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def ngrams(ws: list[str], n: int = N) -> set[tuple[str, ...]]:
    return {tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)}


def overlap_share(text_: str, claim: str, n: int = N) -> float | None:
    """Share of the text's n-grams that also occur in the claim; None if text has < n words."""
    grams = ngrams(words(text_), n)
    if not grams:
        return None
    return len(grams & ngrams(words(claim), n)) / len(grams)


def distribution(values: list[float]) -> list[tuple[str, int]]:
    out = []
    for lo, hi, label in BUCKETS:
        if label == "0%":
            c = sum(1 for v in values if v == 0.0)
        else:
            c = sum(1 for v in values if lo < v <= hi or (hi > 1 and v > lo))
        out.append((label, c))
    return out


def show(title: str, values: list[float]) -> None:
    print(f"\n{title}  (n={len(values)})")
    if not values:
        return
    vs = sorted(values)
    print(f"  mean={sum(vs) / len(vs):.3f}  median={vs[len(vs) // 2]:.3f}  max={vs[-1]:.3f}")
    total = len(values)
    for label, c in distribution(values):
        print(f"  {label:>8s} {c:4d}  {'#' * round(40 * c / total)}")
    print(f"  above {THRESHOLD:.0%}: {sum(1 for v in values if v > THRESHOLD)}")


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    load_dotenv()
    engine = create_engine(os.environ["DATABASE_URL"])
    sql = """
      SELECT p.id, p.abstract, p.disclosure,
             (SELECT text FROM claims c WHERE c.patent_id = p.id AND c.parent IS NULL
              ORDER BY c.number LIMIT 1) AS ref_claim
      FROM patents p ORDER BY p.id"""
    with engine.connect() as c:
        rows = c.execute(text(sql)).all()
    abs_vals, disc_vals, flagged, no_claim = [], [], [], 0
    for pid, abstract, disclosure, ref in rows:
        if not ref:
            no_claim += 1
            continue
        a = overlap_share(abstract, ref)
        if a is not None:
            abs_vals.append(a)
        is_flag = a is not None and a > THRESHOLD
        if is_flag:
            flagged.append(pid)
        if disclosure:
            d = overlap_share(disclosure, ref)
            if d is not None:
                disc_vals.append(d)
        with engine.begin() as c:
            c.execute(text("UPDATE patents SET claim_like_abstract = :f WHERE id = :id"), dict(f=is_flag, id=pid))
    print(f"patents={len(rows)}  without_independent_claim={no_claim}  ({N}-word sequences vs. first independent claim)")
    show("ABSTRACT vs reference claim", abs_vals)
    show("DISCLOSURE vs reference claim", disc_vals)
    print(f"\nclaim_like_abstract set for {len(flagged)} of {len(rows)} patents (abstract overlap > {THRESHOLD:.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
