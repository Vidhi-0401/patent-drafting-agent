import os

import pytest
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from evals.load_data import parent_of, parse_claims

RAW = (
    "1. A device comprising a sensor and a processor. "
    "2. The device of claim 1, wherein the sensor is optical. "
    "3. The device according to claim 2, further comprising a display. "
    "4. A method of using the device of claim 1, the method comprising reading the sensor."
)


def test_parse_numbers_and_text():
    claims = parse_claims(RAW)
    assert [c[0] for c in claims] == [1, 2, 3, 4]
    assert claims[0][1].startswith("A device comprising")


def test_parents():
    assert [c[2] for c in parse_claims(RAW)] == [None, 1, 2, 1]


def test_parent_must_precede_claim():
    assert parent_of("The device of claim 5.", 3) is None


def test_claim_reference_period_not_a_new_claim():
    raw = "1. A thing. 2. The thing as in claim 1. 3. The thing of claim 2."
    assert [c[0] for c in parse_claims(raw)] == [1, 2, 3]


def test_leading_canceled_range_is_skipped():
    raw = "1-12. (canceled) 13. An end effector comprising a cartridge. 14. The end effector of claim 13, wherein it is round."
    assert parse_claims(raw) == [
        (13, "An end effector comprising a cartridge.", None),
        (14, "The end effector of claim 13, wherein it is round.", 13),
    ]


def test_mid_canceled_claim_dropped():
    raw = "1. A thing. 2. (canceled) 3. The thing of claim 1."
    assert [c[0] for c in parse_claims(raw)] == [1, 3]


def test_db_every_dependent_claim_has_valid_parent():
    load_dotenv()
    if "DATABASE_URL" not in os.environ:
        pytest.skip("DATABASE_URL not set")
    try:
        eng = create_engine(os.environ["DATABASE_URL"])
        with eng.connect() as c:
            n = c.execute(text("SELECT count(*) FROM claims")).scalar()
            if not n:
                pytest.skip("claims table empty; run python -m evals.load_data")
            bad = c.execute(
                text(
                    "SELECT count(*) FROM claims c WHERE c.parent IS NOT NULL AND NOT EXISTS "
                    "(SELECT 1 FROM claims p WHERE p.patent_id = c.patent_id AND p.number = c.parent "
                    "AND p.number < c.number)"
                )
            ).scalar()
    except pytest.skip.Exception:
        raise
    except Exception as e:  # DB not reachable
        pytest.skip(f"database unavailable: {type(e).__name__}")
    assert bad == 0
