"""Breadth judge: how much of the REAL independent claim does the GENERATED independent claim cover?

Three LLM calls per patent, all JSON, temperature 0:
  1. extract the elements (limitations) of the real reference claim
  2. extract the elements of the generated claim        (separate call: neither extraction sees the other)
  3. match: for each reference element, is it present / partial / absent in the generated claim?

Reported per patent:
  element coverage      share of the real claim's elements present in the generated claim
                        (strict = present only; score = present + 0.5 * partial)
  extra limitations     generated elements with no counterpart in the real claim. Computed HERE from the matches
                        (all generated elements minus those the matcher used), not taken from the model's own
                        "extra" list; disagreements are recorded as a judge-consistency signal.

The reference claim is the first independent claim of the real patent (see DESIGN.md section 1).
Judge model and prompt version are written to runs.metrics -> 'judge'. Default judge model is a different,
stronger model than the generator (self-preference is a known judge failure mode); override with JUDGE_MODEL.

Usage: python -m evals.judge [--split dev] [--variant baseline_v1] [--limit N] [--force]
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from pydantic import BaseModel, ValidationError  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402

from agent.llm import LLM  # noqa: E402

JUDGE_VERSION = "judge_breadth_v2"  # v1 credited implied/inherent features (see DESIGN.md)
DEFAULT_JUDGE_MODEL = "gemini-3.5-flash"
MAX_ATTEMPTS = 3

# Bins shared by the hand labels (evals/label.py) and the judge, so the two can be compared with kappa.
COVERAGE_LABELS = ["low", "medium", "high"]  # ordered
EXTRA_LABELS = ["little", "some", "most"]  # ordered


def coverage_bin(score: float) -> str:
    """score = (present + 0.5 * partial) / n_reference_elements"""
    return "high" if score >= 0.75 else "medium" if score >= 0.40 else "low"


def extra_bin(share: float) -> str:
    """share = extra generated elements / all generated elements"""
    return "little" if share < 0.25 else "some" if share <= 0.60 else "most"


SYSTEM = "You are a patent attorney who analyses the scope of claims. You reply with a single JSON object and nothing else."

EXTRACT_USER = """Break the patent claim below into its elements (limitations).

Rules:
- One element per distinct component, structural relationship, functional feature or method step. Split lists of components into separate elements.
- Keep each element short and self-contained (a phrase, not the whole claim). Stay close to the claim's own words.
- Include the preamble as an element only if it limits the claim (for example "a method of treating atrial fibrillation"). Skip generic preambles such as "A device" or "A system comprising".
- Do not add anything that is not in the claim, and do not merge unrelated features.

CLAIM:
{claim}

Reply with JSON: {{"elements": ["...", "..."]}}"""

MATCH_USER = """Compare a GENERATED claim against a REFERENCE claim, element by element.

REFERENCE elements:
{ref_list}

GENERATED elements:
{gen_list}

For each REFERENCE element decide whether the GENERATED claim contains it:
- "present": the generated claim itself recites the same limitation (the wording may differ). The limitation must be stated in the generated claim. Do NOT credit a limitation because it is implied, inherent, or would be obvious from the generated claim's other features.
- "partial": a related limitation that is not equivalent. Use "partial" when the generated claim recites the same idea but leaves out a specific the reference element requires (a named algorithm or method, a number, a condition, or a relationship between components), or covers only part of the element.
- "absent": the generated claim does not contain it.
For present or partial, give the id of the generated element that supplies it. Set "narrower": true if that generated element is more specific than the reference element (for example it adds a number, a material or an extra constraint); extra specificity does not stop an element from being "present".
Then list the GENERATED elements that correspond to no reference element: these are extra limitations.

Judge on substance, not on wording, length or how plausible the generated claim sounds. A longer claim is not a better match. When unsure between "present" and "partial", choose "partial"; when unsure between "partial" and "absent", choose "absent". Similar-sounding preambles do not count as a match unless they limit the claim in the same way.

REFERENCE CLAIM:
{ref_claim}

GENERATED CLAIM:
{gen_claim}

Reply with JSON: {{"reference": [{{"id": "R1", "status": "present", "generated_id": "G2", "narrower": false, "reason": "short"}}], "extra_generated": ["G3"]}}"""


class Elements(BaseModel):
    elements: list[str]


class Match(BaseModel):
    id: str
    status: Literal["present", "partial", "absent"]
    generated_id: str | None = None
    narrower: bool = False
    reason: str = ""


class MatchResult(BaseModel):
    reference: list[Match]
    extra_generated: list[str] = []


def _call(llm: LLM, schema, name: str, user: str, steps: list, salt: str = ""):
    """One judged call with parse-retry; every attempt is recorded in `steps`."""
    last = None
    for attempt in range(MAX_ATTEMPTS):
        r = llm.complete(SYSTEM, user, max_tokens=4096, temperature=0.0, json_mode=True,
                         salt=salt + (f"try{attempt}" if attempt else ""))
        step = dict(name=name, tokens_in=r.tokens_in, tokens_out=r.tokens_out, output={"text": r.text, "cached": r.cached})
        try:
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", r.text.strip())
            obj = schema.model_validate(json.loads(raw))
            steps.append(step)
            return obj
        except (json.JSONDecodeError, ValidationError) as e:
            last = f"{type(e).__name__}: {str(e)[:160]}"
            step["output"]["parse_error"] = last
            steps.append(step)
    raise ValueError(f"{name}: unparseable after {MAX_ATTEMPTS} attempts ({last})")


def extract_elements(llm: LLM, claim: str, name: str, steps: list, salt: str = "") -> list[str]:
    els = _call(llm, Elements, name, EXTRACT_USER.format(claim=claim.strip()), steps, salt).elements
    els = [e.strip() for e in els if e and e.strip()]
    if not els:
        raise ValueError(f"{name}: no elements extracted")
    return els


def score_match(ref_elems: list[str], gen_elems: list[str], m: MatchResult) -> dict:
    """Turn the matcher's output into numbers. Defensive: unknown/missing ids are tolerated and counted."""
    ref_ids = [f"R{i}" for i in range(1, len(ref_elems) + 1)]
    gen_ids = [f"G{i}" for i in range(1, len(gen_elems) + 1)]
    by_id = {x.id.strip().upper(): x for x in m.reference}
    counts = {"present": 0, "partial": 0, "absent": 0}
    used: set[str] = set()
    narrower = 0
    matches = []
    for rid in ref_ids:
        x = by_id.get(rid)
        status = x.status if x else "absent"  # a reference element the matcher skipped counts as absent
        gid = (x.generated_id or "").strip().upper() if x else ""
        if status != "absent" and gid in gen_ids:
            used.add(gid)
            narrower += bool(x.narrower)
        elif status != "absent":
            gid = ""  # claimed a match but cited no valid generated element
        else:
            gid = ""
        counts[status] += 1
        matches.append({"id": rid, "status": status, "generated_id": gid or None, "narrower": bool(x.narrower) if x else False,
                        "reason": x.reason if x else "missing from matcher output"})
    extra = [g for g in gen_ids if g not in used]
    reported = {e.strip().upper() for e in m.extra_generated}
    n_ref, n_gen = len(ref_ids), len(gen_ids)
    return {
        "n_ref_elements": n_ref,
        "n_gen_elements": n_gen,
        "n_present": counts["present"],
        "n_partial": counts["partial"],
        "n_absent": counts["absent"],
        "n_narrower": narrower,
        "n_extra": len(extra),
        "coverage_strict": counts["present"] / n_ref,
        "coverage_score": (counts["present"] + 0.5 * counts["partial"]) / n_ref,
        "extra_share": len(extra) / n_gen,
        "extra_list_disagreement": len(reported ^ set(extra)),  # judge consistency: its own list vs the derived one
        "ref_elements": ref_elems,
        "gen_elements": gen_elems,
        "matches": matches,
        "extra": extra,
    }


def judge_pair(llm: LLM, ref_claim: str, gen_claim: str, salt: str = "") -> tuple[dict, list]:
    steps: list = []
    ref_elems = extract_elements(llm, ref_claim, "judge_extract_reference", steps, salt)
    gen_elems = extract_elements(llm, gen_claim, "judge_extract_generated", steps, salt)
    user = MATCH_USER.format(
        ref_list="\n".join(f"R{i}: {e}" for i, e in enumerate(ref_elems, 1)),
        gen_list="\n".join(f"G{i}: {e}" for i, e in enumerate(gen_elems, 1)),
        ref_claim=ref_claim.strip(),
        gen_claim=gen_claim.strip(),
    )
    m = _call(llm, MatchResult, "judge_match", user, steps, salt)
    result = score_match(ref_elems, gen_elems, m)
    result["coverage_bin"] = coverage_bin(result["coverage_score"])
    result["extra_bin"] = extra_bin(result["extra_share"])
    result["model"] = llm.model
    result["prompt_version"] = JUDGE_VERSION
    return result, steps


def fetch_pairs(engine, variant: str, split: str) -> list[dict]:
    """(patent, run, real reference claim, generated independent claim) for every successful run of a variant."""
    from evals.baseline import build_claims, parse_draft  # local import: baseline imports the metrics stack

    sql = """SELECT r.id, p.id, r.metrics,
                    (SELECT text FROM claims c WHERE c.patent_id = p.id AND c.parent IS NULL ORDER BY c.number LIMIT 1),
                    (SELECT output->>'text' FROM steps s WHERE s.run_id = r.id AND s.name = 'baseline_draft'
                       AND NOT (s.output ? 'parse_error') ORDER BY s.idx DESC LIMIT 1)
             FROM runs r JOIN patents p ON p.id = r.patent_id
             WHERE r.variant = :v AND p.split = :s ORDER BY p.id"""
    out = []
    with engine.connect() as c:
        for run_id, pid, metrics, ref, raw in c.execute(text(sql), dict(v=variant, s=split)).all():
            if metrics.get("failed") or not raw or not ref:
                continue
            claims = build_claims(parse_draft(raw))
            out.append(dict(run_id=run_id, patent_id=pid, metrics=metrics, ref_claim=ref, gen_claim=claims[1],
                            gen_dependents={k: v for k, v in claims.items() if k > 1}))
    return out


def store(engine, run_id: int, result: dict, steps: list) -> None:
    with engine.begin() as c:
        c.execute(text("UPDATE runs SET metrics = metrics || jsonb_build_object('judge', CAST(:j AS JSONB)) WHERE id = :id"),
                  dict(j=json.dumps(result), id=run_id))
        c.execute(text("DELETE FROM steps WHERE run_id = :id AND name LIKE 'judge_%'"), dict(id=run_id))
        base = c.execute(text("SELECT coalesce(max(idx), -1) + 1 FROM steps WHERE run_id = :id"), dict(id=run_id)).scalar()
        for i, s in enumerate(steps):
            c.execute(
                text("INSERT INTO steps (run_id, idx, kind, name, output, tokens_in, tokens_out) "
                     "VALUES (:r, :i, 'llm_call', :n, CAST(:o AS JSONB), :ti, :to)"),
                dict(r=run_id, i=base + i, n=s["name"], o=json.dumps(s["output"]), ti=s["tokens_in"], to=s["tokens_out"]),
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--allow-test", action="store_true", help="required to touch the held-out test set")
    ap.add_argument("--variant", default="baseline_v1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="re-judge runs that already have a judge result")
    ap.add_argument("--salt", default="")
    a = ap.parse_args()
    if a.split == "test" and not a.allow_test:
        print("The test split is held out. Pass --allow-test to judge it.")
        return 1
    load_dotenv()
    engine = create_engine(os.environ["DATABASE_URL"])
    llm = LLM(engine, model=os.environ.get("JUDGE_MODEL") or DEFAULT_JUDGE_MODEL)
    pairs = fetch_pairs(engine, a.variant, a.split)
    if not a.force:
        pairs = [p for p in pairs if (p["metrics"].get("judge") or {}).get("prompt_version") != JUDGE_VERSION
                 or (p["metrics"].get("judge") or {}).get("model") != llm.model]
    if a.limit:
        pairs = pairs[: a.limit]
    print(f"{len(pairs)} outputs to judge ({a.split}, judge={llm.model}, prompt={JUDGE_VERSION})")
    for i, p in enumerate(pairs, 1):
        try:
            res, steps = judge_pair(llm, p["ref_claim"], p["gen_claim"], a.salt)
        except (ValueError, RuntimeError) as e:
            print(f"[{i}/{len(pairs)}] {p['patent_id']}: JUDGE FAILED ({e})")
            continue
        store(engine, p["run_id"], res, steps)
        print(f"[{i}/{len(pairs)}] {p['patent_id']}: ref={res['n_ref_elements']} gen={res['n_gen_elements']} "
              f"present={res['n_present']} partial={res['n_partial']} absent={res['n_absent']} extra={res['n_extra']} "
              f"-> coverage={res['coverage_bin']} extra={res['extra_bin']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
