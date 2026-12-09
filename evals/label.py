"""Export the dev outputs to a CSV for hand labelling. The CSV contains NO judge output, so your labels stay
independent of the judge; the order is shuffled (seeded) so position cannot leak anything either.

For each row, read the REAL claim and the GENERATED claim, then fill two columns:

  human_coverage  How much of the real claim's limitations appear (in some form) in the generated claim?
        high    nearly all of them (roughly 75% or more)
        medium  roughly 40% to 75%
        low     fewer than about 40%

  human_extra     How much of the generated claim is NOT in the real claim (limitations the real claim lacks)?
        little  under about 25% of the generated claim
        some    about 25% to 60%
        most    more than about 60%

Judge on substance, not on wording: "a fastener" and "a screw" count as the same limitation only if you would
say the real claim's limitation is satisfied. Use the notes column for anything unclear. Save your labelled
copy as evals/labels/dev_labeled.csv, then run `python -m evals.agreement`.

Usage: python -m evals.label [--variant baseline_v1] [--split dev] [--seed 0] [--out evals/labels/dev_to_label.csv]
"""

import argparse
import csv
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402

from evals.judge import COVERAGE_LABELS, EXTRA_LABELS, fetch_pairs  # noqa: E402

COLUMNS = ["patent_id", "real_independent_claim", "generated_independent_claim", "human_coverage", "human_extra", "notes"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="baseline_v1")
    ap.add_argument("--split", choices=["dev"], default="dev")  # labelling is dev-only by design
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="evals/labels/dev_to_label.csv")
    ap.add_argument("--force", action="store_true", help="overwrite an existing export")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.force:
        print(f"{out} already exists; refusing to overwrite it (it may hold labels). Use --force to replace it.")
        return 1
    load_dotenv()
    pairs = fetch_pairs(create_engine(os.environ["DATABASE_URL"]), a.variant, a.split)
    random.Random(a.seed).shuffle(pairs)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig so Excel opens it correctly
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for p in pairs:
            w.writerow([p["patent_id"], p["ref_claim"], p["gen_claim"], "", "", ""])
    print(f"Wrote {len(pairs)} rows to {out}")
    print(f"Fill human_coverage with one of {COVERAGE_LABELS} and human_extra with one of {EXTRA_LABELS}.")
    print("Definitions are at the top of evals/label.py. Save the labelled copy as evals/labels/dev_labeled.csv.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
