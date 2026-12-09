"""Results table for a variant: all patents, the clean subset, and the claim_like_abstract slice.

Rates are pooled over patents (e.g. total antecedent errors / total claims) and shown with a 95% bootstrap
interval over patents, because with small n (the 30-patent dev set) a single number is easy to over-read.
Failed runs (output never parsed) are counted separately and excluded from the rates.

Usage: python -m evals.report [--variant baseline_v1] [--split dev|test|all]
"""

import argparse
import os
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402


def load(engine, variant: str, split: str) -> list[dict]:
    sql = """SELECT p.id, p.split, p.claim_like_abstract, r.metrics, r.cost_usd, r.latency_s
             FROM runs r JOIN patents p ON p.id = r.patent_id
             WHERE r.variant = :v AND (:s = 'all' OR p.split = :s) ORDER BY p.id"""
    with engine.connect() as c:
        rows = c.execute(text(sql), dict(v=variant, s=split)).all()
    return [dict(id=r[0], split=r[1], flagged=bool(r[2]), m=r[3], cost=float(r[4] or 0), latency=float(r[5] or 0)) for r in rows]


def ratio(rows: list[dict], num: str, den: str) -> float | None:
    d = sum(r["m"][den] for r in rows)
    return sum(r["m"][num] for r in rows) / d if d else None


def ratio_ci(rows: list[dict], num: str, den: str, n_boot: int = 1000, seed: int = 0):
    if len(rows) < 2:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        s = [rows[rng.randrange(len(rows))] for _ in rows]
        v = ratio(s, num, den)
        if v is not None:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def fmt(v, kind="num", ci=None) -> str:
    if v is None:
        return "-"
    s = f"{v:.1%}" if kind == "pct" else f"{v:.3f}" if kind == "rate" else f"{v:.2f}" if kind == "usd" else f"{v:.1f}"
    if ci:
        lo, hi = ci
        s += f" [{lo:.1%}, {hi:.1%}]" if kind == "pct" else f" [{lo:.3f}, {hi:.3f}]"
    return s


def column(rows: list[dict]) -> dict[str, str]:
    ok = [r for r in rows if not r["m"].get("failed")]
    failed = len(rows) - len(ok)
    out = {"n patents": str(len(rows)), "failed runs": str(failed)}
    if not ok:
        return out
    out["antecedent errors / claim"] = fmt(ratio(ok, "antecedent_errors", "n_claims"), "rate", ratio_ci(ok, "antecedent_errors", "n_claims"))
    out["% claims with >=1 antecedent error"] = fmt(ratio(ok, "claims_with_error", "n_claims"), "pct", ratio_ci(ok, "claims_with_error", "n_claims"))
    out["% claim terms supported (strict)"] = fmt(ratio(ok, "terms_supported_strict", "terms_total"), "pct", ratio_ci(ok, "terms_supported_strict", "terms_total"))
    out["% claim terms supported (lenient)"] = fmt(ratio(ok, "terms_supported_lenient", "terms_total"), "pct", ratio_ci(ok, "terms_supported_lenient", "terms_total"))
    out["dependency errors / claim"] = fmt(ratio(ok, "dependency_errors", "n_claims"), "rate")
    out["claims / patent (mean)"] = fmt(statistics.mean(r["m"]["n_claims"] for r in ok))
    out["dependent claims / patent (mean)"] = fmt(statistics.mean(r["m"]["n_dependent"] for r in ok))
    out["% patents with 5-8 dependents"] = fmt(sum(1 for r in ok if 5 <= r["m"]["n_dependent"] <= 8) / len(ok), "pct")
    out["description words (mean)"] = fmt(statistics.mean(r["m"]["description_words"] for r in ok), "num")
    out["cost / patent, USD (est. list price)"] = f"${statistics.mean(r['cost'] for r in ok):.4f}"
    out["latency / patent, s (mean, median)"] = f"{statistics.mean(r["latency"] for r in ok):.1f}, {statistics.median(r['latency'] for r in ok):.1f}"
    out["LLM calls / patent (mean)"] = fmt(statistics.mean(r["m"]["attempts"] for r in ok), "num")
    j = [{"m": r["m"]["judge"]} for r in ok if r["m"].get("judge")]
    if j:
        out["-- breadth judge --"] = ""
        out["n judged"] = str(len(j))
        out["element coverage, strict (present only)"] = fmt(ratio(j, "n_present", "n_ref_elements"), "pct", ratio_ci(j, "n_present", "n_ref_elements"))
        out["element coverage (present + half partial)"] = fmt(
            (sum(r["m"]["n_present"] + 0.5 * r["m"]["n_partial"] for r in j) / sum(r["m"]["n_ref_elements"] for r in j)), "pct")
        out["extra limitations / patent (mean)"] = fmt(statistics.mean(r["m"]["n_extra"] for r in j), "num")
        out["extra share of generated elements"] = fmt(ratio(j, "n_extra", "n_gen_elements"), "pct", ratio_ci(j, "n_extra", "n_gen_elements"))
        out["real-claim elements / patent (mean)"] = fmt(statistics.mean(r["m"]["n_ref_elements"] for r in j), "num")
        out["generated elements / patent (mean)"] = fmt(statistics.mean(r["m"]["n_gen_elements"] for r in j), "num")
        out["judge model, prompt"] = "; ".join(sorted({f"{r['m']['model']}, {r['m']['prompt_version']}" for r in j}))
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="baseline_v1")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    a = ap.parse_args()
    load_dotenv()
    rows = load(create_engine(os.environ["DATABASE_URL"]), a.variant, a.split)
    cols = {
        "All": column(rows),
        "Clean (abstract not claim-like)": column([r for r in rows if not r["flagged"]]),
        "claim_like_abstract": column([r for r in rows if r["flagged"]]),
    }
    metrics = list(dict.fromkeys(m for c in cols.values() for m in c))
    print(f"\nvariant={a.variant}  split={a.split}\n")
    print("| Metric | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for m in metrics:
        print(f"| {m} | " + " | ".join(c.get(m, "-") for c in cols.values()) + " |")
    print("\nRates are pooled over patents; brackets are 95% bootstrap intervals over patents.")
    print("Cost is the estimated paid-tier list price; the free tier costs $0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
