"""Agreement between your hand labels and the breadth judge (Cohen's kappa).

Two ordinal dimensions, each compared on the same bins the labelling sheet uses:
  coverage  low / medium / high      (share of the real claim's elements present in the generated claim)
  extra     little / some / most     (share of the generated claim that is not in the real claim)

Reported per dimension: n, raw agreement, Cohen's kappa, linearly weighted kappa (near-misses count as partial
agreement, which suits ordinal bins), a 95% bootstrap interval for kappa, the confusion matrix (rows = human,
columns = judge) and the direction of disagreement. With ~30 items the interval is wide and kappa is unstable
when one bin dominates; read it with the confusion matrix, not alone.

Usage: python -m evals.agreement [--labels evals/labels/dev_labeled.csv] [--variant baseline_v1]
"""

import argparse
import csv
import os
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402

from evals.judge import COVERAGE_LABELS, EXTRA_LABELS  # noqa: E402


def cohen_kappa(a: list[str], b: list[str], labels: list[str], weights: str = "none") -> float | None:
    """Cohen's kappa for two raters. weights: 'none' (nominal) or 'linear' (ordinal, labels in order)."""
    k, n = len(labels), len(a)
    if n == 0:
        return None
    idx = {lab: i for i, lab in enumerate(labels)}
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    row = [sum(r) for r in obs]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]

    def w(i: int, j: int) -> float:  # disagreement weight
        if weights == "linear":
            return abs(i - j) / (k - 1) if k > 1 else 0.0
        return 0.0 if i == j else 1.0

    d_obs = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k)) / n
    d_exp = sum(w(i, j) * row[i] * col[j] for i in range(k) for j in range(k)) / (n * n)
    if d_exp == 0:
        return None  # one rater used a single label throughout: kappa is undefined
    return 1.0 - d_obs / d_exp


def kappa_ci(a, b, labels, weights, n_boot: int = 2000, seed: int = 0):
    rng = random.Random(seed)
    n = len(a)
    vals = []
    for _ in range(n_boot):
        ix = [rng.randrange(n) for _ in range(n)]
        v = cohen_kappa([a[i] for i in ix], [b[i] for i in ix], labels, weights)
        if v is not None:
            vals.append(v)
    if len(vals) < 100:
        return None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def interpret(k: float | None) -> str:
    if k is None:
        return "undefined"
    return ("poor" if k < 0.0 else "slight" if k < 0.21 else "fair" if k < 0.41 else "moderate" if k < 0.61
            else "substantial" if k < 0.81 else "almost perfect")


def report(name: str, human: list[str], judge: list[str], labels: list[str]) -> None:
    n = len(human)
    agree = sum(h == j for h, j in zip(human, judge)) / n
    kn, kl = cohen_kappa(human, judge, labels), cohen_kappa(human, judge, labels, "linear")
    ci = kappa_ci(human, judge, labels, "linear")
    order = {lab: i for i, lab in enumerate(labels)}
    higher = sum(order[j] > order[h] for h, j in zip(human, judge))
    lower = sum(order[j] < order[h] for h, j in zip(human, judge))
    f = lambda v: "undefined" if v is None else f"{v:.3f}"  # noqa: E731
    print(f"\n== {name}  (n={n})")
    print(f"raw agreement: {agree:.1%}")
    print(f"Cohen's kappa: {f(kn)} ({interpret(kn)})   weighted (linear): {f(kl)} ({interpret(kl)})"
          + (f"   95% CI for weighted: [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""))
    print(f"judge rates higher than you in {higher} cases, lower in {lower}")
    print("confusion matrix (rows = you, columns = judge):")
    cnt = Counter(zip(human, judge))
    print("            " + "".join(f"{lab:>9}" for lab in labels))
    for h in labels:
        print(f"  {h:>9} " + "".join(f"{cnt[(h, j)]:>9}" for j in labels))
    print(f"label counts  you: {dict(Counter(human))}   judge: {dict(Counter(judge))}")


def show_disagreements(name: str, cases: list[tuple], labels: list[str], judged: dict, top: int = 5) -> None:
    """Largest gaps first (distance in bins), with the judge's raw numbers so you can see why."""
    order = {lab: i for i, lab in enumerate(labels)}
    rows = sorted(((abs(order[h] - order[j]), pid, h, j, notes) for pid, h, j, notes in cases if h != j), reverse=True)
    print(f"\n-- {name}: biggest disagreements ({len(rows)} of {len(cases)} items differ; showing {min(top, len(rows))})")
    if not rows:
        print("   none: you and the judge agree on every item")
    for dist, pid, h, j, notes in rows[:top]:
        jd = judged[pid]
        print(f"   {pid}: you={h:<7} judge={j:<7} (gap {dist} bin{'s' if dist > 1 else ''}) "
              f"judge saw present={jd['n_present']} partial={jd['n_partial']} absent={jd['n_absent']} of {jd['n_ref_elements']} real elements, "
              f"{jd['n_extra']} extra of {jd['n_gen_elements']} generated"
              + (f" | your note: {notes}" if notes else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="evals/labels/dev_labeled.csv")
    ap.add_argument("--variant", default="baseline_v1")
    a = ap.parse_args()
    path = Path(a.labels)
    if not path.exists():
        print(f"{path} not found. Run `python -m evals.label`, label the CSV, and save it as {path}.")
        return 1
    load_dotenv()
    engine = create_engine(os.environ["DATABASE_URL"])
    with engine.connect() as c:
        judged = {r[0]: r[1] for r in c.execute(
            text("SELECT patent_id, metrics->'judge' FROM runs WHERE variant = :v AND metrics ? 'judge'"), dict(v=a.variant)).all()}
    cov_h, cov_j, ext_h, ext_j, problems, skipped = [], [], [], [], [], 0
    cov_cases, ext_cases = [], []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = row["patent_id"].strip()
            hc, he = row["human_coverage"].strip().lower(), row["human_extra"].strip().lower()
            if not hc and not he:
                skipped += 1
                continue
            if pid not in judged:
                problems.append(f"{pid}: no judge result (run `python -m evals.judge`)")
                continue
            if hc and hc not in COVERAGE_LABELS:
                problems.append(f"{pid}: human_coverage '{hc}' is not one of {COVERAGE_LABELS}")
                continue
            if he and he not in EXTRA_LABELS:
                problems.append(f"{pid}: human_extra '{he}' is not one of {EXTRA_LABELS}")
                continue
            if hc:
                cov_h.append(hc)
                cov_j.append(judged[pid]["coverage_bin"])
                cov_cases.append((pid, hc, judged[pid]["coverage_bin"], row.get("notes", "").strip()))
            if he:
                ext_h.append(he)
                ext_j.append(judged[pid]["extra_bin"])
                ext_cases.append((pid, he, judged[pid]["extra_bin"], row.get("notes", "").strip()))
    print(f"labels file: {path}   unlabelled rows skipped: {skipped}")
    for p in problems:
        print("  WARNING:", p)
    if cov_h:
        report("element coverage", cov_h, cov_j, COVERAGE_LABELS)
        show_disagreements("element coverage", cov_cases, COVERAGE_LABELS, judged)
    if ext_h:
        report("extra limitations", ext_h, ext_j, EXTRA_LABELS)
        show_disagreements("extra limitations", ext_cases, EXTRA_LABELS, judged)
    if not cov_h and not ext_h:
        print("No labelled rows found.")
        return 1
    print("\nJudge: model/prompt versions in this comparison:",
          sorted({(j["model"], j["prompt_version"]) for j in judged.values()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
