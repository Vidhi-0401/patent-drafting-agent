"""Stress-test the antecedent-basis checker on real, human-written claims.

Real examiner-allowed claims are (almost) always correct, so every flag on them is a
presumed checker false positive (FP). This script reports:

  * the flagged-claim rate and issues/claim, with the most common flagged terms
  * a sample of flagged claims, for eyeballing
  * --ablate: a cumulative table, adding one fix at a time (paste into DESIGN.md)
  * --plant:  recall on planted errors (a term from a different patent introduced with
              "the" and no antecedent) and the FP rate on planted *valid* references,
              so loosening the checker can't silently hide real errors

Usage: python -m evals.stress_checker [--ablate] [--plant] [--examples 20]
"""

import argparse
import collections
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402

from checkers.antecedent import (  # noqa: E402
    ALL_FIXES,
    LOOSE_FIXES,
    NO_FIXES,
    _parse,
    _words_and_head,
    check_antecedent_basis,
    referenced_claims,
)

FIX_ORDER = ["head_match", "bare_nouns", "quantifiers", "exempt_heads", "multi_parent", "possessive", "root_fallback", "missed_indef", "inherent", "preamble_subject", "anatomy", "transition"]


def load_claims() -> dict[str, dict[int, str]]:
    load_dotenv()
    engine = create_engine(os.environ["DATABASE_URL"])
    with engine.connect() as c:
        rows = c.execute(text("SELECT patent_id, number, text FROM claims ORDER BY patent_id, number")).all()
    out: dict[str, dict[int, str]] = collections.defaultdict(dict)
    for pid, n, t in rows:
        out[pid][n] = t
    return out


def run(by_patent, fixes):
    issues_all, n_claims = [], 0
    for pid, claims in by_patent.items():
        n_claims += len(claims)
        for i in check_antecedent_basis(claims, fixes):
            issues_all.append((pid, i, claims[i.claim]))
    return n_claims, issues_all


def rates(by_patent, fixes):
    n_claims, issues = run(by_patent, fixes)
    flagged = {(pid, i.claim) for pid, i, _ in issues}
    return n_claims, issues, len(flagged) / n_claims, len(issues) / n_claims


def ablate(by_patent) -> None:
    print("\n| Fixes enabled (cumulative) | Flagged claims | Issues / claim |")
    print("|---|---|---|")
    enabled: list[str] = []
    for label in ["none (v0 baseline)"] + FIX_ORDER:
        if label in FIX_ORDER:
            enabled.append(label)
            label = "+ " + label
        _, _, fr, ipc = rates(by_patent, frozenset(enabled))
        print(f"| {label} | {fr:.1%} | {ipc:.3f} |")
    _, _, fr, ipc = rates(by_patent, LOOSE_FIXES)
    print(f"| + loose_match (optional; lowers recall) | {fr:.1%} | {ipc:.3f} |")


def _introduced_heads(claim_text: str) -> list[str]:
    heads = []
    for ch in _parse(claim_text):
        if ch.toks[0][0] in ("a", "an"):
            _, h = _words_and_head(ch.toks, ALL_FIXES)
            if h:
                heads.append(h)
    return heads


def plant(by_patent, fixes=ALL_FIXES) -> None:  # noqa: C901
    """Append ', wherein the X is adjusted' to a dependent claim.
    Error case: X is a noun from a different patent (absent from this patent's claims).
    Valid case: X is a term introduced in the claim's own parent (must NOT be flagged)."""
    rng = random.Random(0)
    pids = sorted(by_patent)
    detected = total_err = fp = total_ok = 0
    missed: list[str] = []
    for pid in pids:
        claims = by_patent[pid]
        dep = [n for n in sorted(claims) if n > 1 and "claim" in claims[n].lower()]
        if not dep:
            continue
        n = rng.choice(dep)
        own_text = " ".join(claims.values()).lower()
        refs = [p for p in referenced_claims(claims[n]) if p in claims and p < n]
        own_heads = _introduced_heads(claims[refs[0]]) if refs else []
        other = rng.choice([p for p in pids if p != pid])
        foreign = [h for h in _introduced_heads(by_patent[other][min(by_patent[other])]) if h not in own_text]
        base = claims[n].rstrip().rstrip(".")
        if foreign:
            f = foreign[0]
            planted = dict(claims)
            planted[n] = f"{base}, wherein the {f} is adjusted."
            iss = check_antecedent_basis(planted, fixes)
            total_err += 1
            hit = any(i.claim == n and f in i.term for i in iss)
            detected += hit
            if not hit:
                missed.append(f)
        if own_heads:
            h = own_heads[0]
            planted = dict(claims)
            planted[n] = f"{base}, wherein the {h} is adjusted."
            iss = check_antecedent_basis(planted, fixes)
            total_ok += 1
            fp += any(i.claim == n and h in i.term for i in iss)
    print(f"\nplanted errors detected: {detected}/{total_err} = {detected / max(1, total_err):.1%}")
    print(f"missed planted nouns: {sorted(missed)}")
    print(f"planted valid references wrongly flagged: {fp}/{total_ok} = {fp / max(1, total_ok):.1%}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", type=int, default=20)
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--plant", action="store_true")
    ap.add_argument("--baseline", action="store_true", help="run with no fixes (v0 behaviour)")
    a = ap.parse_args()
    by_patent = load_claims()
    fixes = NO_FIXES if a.baseline else ALL_FIXES
    n_claims, issues, frate, ipc = rates(by_patent, fixes)
    print(f"patents={len(by_patent)} claims={n_claims}  fixes={'none' if a.baseline else 'all'}")
    print(f"issues={len(issues)}  issues/claim={ipc:.3f}")
    print(f"flagged-claim rate (presumed false positives) = {frate:.1%}")
    print("\nmost common flagged terms:")
    for term, c in collections.Counter(i.term for _, i, _ in issues).most_common(20):
        print(f"  {c:4d}  {term}")
    print(f"\n{a.examples} random flagged examples:")
    rng = random.Random(0)
    for pid, i, claim in rng.sample(issues, min(a.examples, len(issues))):
        k = claim.lower().find(i.term.split()[-1])
        snippet = claim[max(0, k - 70) : k + 70].replace("\n", " ") if k >= 0 else claim[:140]
        print(f"  [{pid} cl.{i.claim}] '{i.term}' :: ...{snippet}...")
    if a.ablate:
        ablate(by_patent)
    if a.plant:
        plant(by_patent, fixes)
        if not a.baseline:
            print("-- with loose_match:")
            plant(by_patent, LOOSE_FIXES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
