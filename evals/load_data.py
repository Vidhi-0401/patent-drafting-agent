"""Load ~200 granted patents from one CPC class into the `patents` and `claims` tables.

Source: HUPD (Harvard USPTO Patent Dataset), January-2016 sample tarball, downloaded
straight from the Hugging Face Hub. The `datasets` loading script for HUPD no longer
works with datasets>=4, so we read the JSON files in the archive directly.

Note: HUPD claims are the claims of the *application* as published, and
decision == ACCEPTED means the application was later granted.

Usage:
    python -m evals.load_data [--cpc A61B] [--limit 200] [--reset]
"""

import argparse
import json
import os
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

HUPD_URL = "https://huggingface.co/datasets/HUPD/hupd/resolve/main/data/sample-jan-2016.tar.gz"
RAW_DIR = Path(__file__).parent / "data" / "hupd_raw"
TARBALL = RAW_DIR / "sample-jan-2016.tar.gz"

MIN_CLAIMS = 6
MAX_CLAIMS = 40
_PARENT_RE = re.compile(r"\bclaims?\s+(\d{1,3})\b", re.I)
_CANCELED_RANGE_RE = re.compile(r"^\s*(?:\d+\s*(?:-\s*\d+)?\s*\.\s*\(\s*cancell?ed\s*\)\s*\.?\s*)+", re.I)
_CANCELED_BODY_RE = re.compile(r"^\(?\s*cancell?ed\s*\)?\.?$", re.I)
_SECTION_MARK_RE = re.compile(r"<SOH>.*?<EOH>", re.S)


def parse_claims(raw: str) -> list[tuple[int, str, int | None]]:
    """Split a HUPD claims string ("1. A device ... 2. The device of claim 1 ...")
    into (number, text, parent) tuples. Numbers must run consecutively from the first live claim; if
    the sequence breaks, parsing stops (the caller drops patents with too few claims)."""
    raw = raw.strip()
    # Claims may begin after a canceled range, e.g. "1-12. (canceled) 13. An end effector ..."
    raw = _CANCELED_RANGE_RE.sub("", raw, count=1).strip()
    first = re.match(r"(\d+)\s*\.", raw)
    starts: list[tuple[int, int, int]] = []  # (number, start_of_marker, start_of_text)
    pos, expected = 0, int(first.group(1)) if first else 1
    while True:
        pat = re.compile(rf"(?:^|(?<=\s)){expected}\s*\.\s+(?=\S)")
        m = None
        for cand in pat.finditer(raw, pos):
            # skip "... of claim 2. " style references
            if re.search(r"claims?\s*$", raw[max(0, cand.start() - 8) : cand.start()], re.I):
                continue
            m = cand
            break
        if m is None:
            break
        starts.append((expected, m.start(), m.end()))
        pos, expected = m.end(), expected + 1
    out = []
    for i, (num, _, text_start) in enumerate(starts):
        end = starts[i + 1][1] if i + 1 < len(starts) else len(raw)
        body = " ".join(raw[text_start:end].split())
        if _CANCELED_BODY_RE.match(body):
            continue  # canceled in the middle of the set
        out.append((num, body, parent_of(body, num)))
    return out


def parent_of(text: str, number: int) -> int | None:
    """Parent claim number from "of claim N" text; None for independent claims."""
    m = _PARENT_RE.search(text)
    if not m:
        return None
    p = int(m.group(1))
    return p if 0 < p < number else None


def clean_section(s: str) -> str:
    return " ".join(_SECTION_MARK_RE.sub(" ", s or "").split())


def download() -> None:
    if TARBALL.exists():
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {HUPD_URL} ...")
    urllib.request.urlretrieve(HUPD_URL, TARBALL)


def iter_candidates(cpc: str):
    with tarfile.open(TARBALL) as tf:
        for member in tf:
            if not (member.isfile() and member.name.endswith(".json")):
                continue
            d = json.load(tf.extractfile(member))
            if d.get("decision") != "ACCEPTED" or not d.get("patent_number"):
                continue
            if not d.get("main_cpc_label", "").startswith(cpc):
                continue
            claims = parse_claims(d.get("claims", ""))
            if not (MIN_CLAIMS <= len(claims) <= MAX_CLAIMS):
                continue
            numbers = {n for n, _, _ in claims}
            referenced = {int(m.group(1)) for _, body, _ in claims for m in [_PARENT_RE.search(body)] if m}
            if any(r not in numbers and r < max(numbers) for r in referenced):
                continue  # references a claim we could not parse/that was canceled
            background = clean_section(d.get("background", ""))
            if len(background) < 200 or len(d.get("abstract", "")) < 100:
                continue
            yield d, claims, background


def load(cpc: str, limit: int, reset: bool) -> dict:
    load_dotenv()
    url = os.environ["DATABASE_URL"]
    engine = create_engine(url)
    download()
    rows = []
    for d, claims, background in iter_candidates(cpc):
        rows.append((d, claims, background))
    rows.sort(key=lambda r: r[0]["patent_number"])  # deterministic selection
    rows = rows[:limit]
    with engine.begin() as conn:
        if reset:
            conn.execute(text("TRUNCATE steps, runs, claims, patents RESTART IDENTITY CASCADE"))
        for d, claims, background in rows:
            pid = d["patent_number"]
            conn.execute(
                text(
                    "INSERT INTO patents (id, cpc_class, title, abstract, background) "
                    "VALUES (:id, :cpc, :title, :abstract, :bg) ON CONFLICT (id) DO NOTHING"
                ),
                dict(id=pid, cpc=d["main_cpc_label"], title=d["title"], abstract=d["abstract"], bg=background),
            )
            conn.execute(text("DELETE FROM claims WHERE patent_id = :id"), dict(id=pid))
            for num, body, parent in claims:
                conn.execute(
                    text("INSERT INTO claims (patent_id, number, text, parent) VALUES (:p, :n, :t, :par)"),
                    dict(p=pid, n=num, t=body, par=parent),
                )
        summary = {
            "patents": conn.execute(text("SELECT count(*) FROM patents")).scalar(),
            "claims": conn.execute(text("SELECT count(*) FROM claims")).scalar(),
            "independent_claims": conn.execute(text("SELECT count(*) FROM claims WHERE parent IS NULL")).scalar(),
            "dependent_claims": conn.execute(text("SELECT count(*) FROM claims WHERE parent IS NOT NULL")).scalar(),
        }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpc", default="A61B")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--reset", action="store_true", help="truncate tables first")
    a = ap.parse_args()
    s = load(a.cpc, a.limit, a.reset)
    print(f"Loaded CPC {a.cpc}:")
    for k, v in s.items():
        print(f"  {k:20s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
