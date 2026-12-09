"""Fix the dev / held-out test split, once.

Dev  (30 patents): the only set used for prompt iteration.
Test (166 patents): held out; nothing is tuned on it.

The split is seeded and *stratified*: the claim_like_abstract patents are spread across dev and test in the
same proportion as in the full set (20 / 196 -> 3 of the 30 dev patents). Run `python -m evals.check_leakage`
first so claim_like_abstract is populated.

The split is stored in patents.split. Re-running refuses to change an existing split unless --force, so the
held-out set cannot drift by accident.

Usage: python -m evals.make_splits [--dev 30] [--seed 0] [--force]
"""

import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402


def choose_dev(flagged: list[str], clean: list[str], n_dev: int = 30, seed: int = 0) -> set[str]:
    """Seeded stratified sample: flagged patents get their proportional share of the dev slots."""
    total = len(flagged) + len(clean)
    k_flagged = round(n_dev * len(flagged) / total)
    rng = random.Random(seed)
    dev = set(rng.sample(sorted(flagged), k_flagged))
    dev |= set(rng.sample(sorted(clean), n_dev - k_flagged))
    return dev


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    load_dotenv()
    engine = create_engine(os.environ["DATABASE_URL"])
    with engine.begin() as c:
        rows = c.execute(text("SELECT id, claim_like_abstract, split FROM patents ORDER BY id")).all()
        if any(r[1] is None for r in rows):
            print("claim_like_abstract is not populated: run `python -m evals.check_leakage` first.")
            return 1
        if any(r[2] for r in rows) and not a.force:
            n = sum(1 for r in rows if r[2] == "dev")
            print(f"Split already exists (dev={n}). Refusing to change it; use --force to override.")
            return 1
        flagged = [r[0] for r in rows if r[1]]
        clean = [r[0] for r in rows if not r[1]]
        dev = choose_dev(flagged, clean, a.dev, a.seed)
        for pid, *_ in rows:
            c.execute(text("UPDATE patents SET split = :s WHERE id = :id"), dict(s="dev" if pid in dev else "test", id=pid))
    nf_dev = len(dev & set(flagged))
    print(f"dev={len(dev)} (claim_like_abstract: {nf_dev}, clean: {len(dev) - nf_dev})")
    print(f"test={len(rows) - len(dev)} (claim_like_abstract: {len(flagged) - nf_dev}, clean: {len(clean) - (len(dev) - nf_dev)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
