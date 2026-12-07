import inspect
import os

import pytest
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from evals import make_disclosures as md

CLAIM_1 = "A catheter comprising a shaft having a distal tip, wherein the tip carries a balloon."


def test_build_prompt_takes_only_title_abstract_background():
    assert list(inspect.signature(md.build_prompt).parameters) == ["title", "abstract", "background"]


def test_prompt_contains_no_claim_text():
    system, user = md.build_prompt("Catheter", "A device for blood vessels.", "Background about vessels.")
    for prompt in (system, user):
        assert CLAIM_1 not in prompt
        assert "wherein the tip carries" not in prompt


def test_pending_query_does_not_select_claims():
    assert "claims" not in md.PENDING_SQL.lower()


def test_banned_word_detection():
    assert md.violations("A device comprising a sensor, wherein said sensor") == ["comprising", "said", "wherein"]
    assert md.violations("We built a sensor that reads the heart rate.") == []


def test_real_prompts_exclude_claim_one():
    load_dotenv()
    if "DATABASE_URL" not in os.environ:
        pytest.skip("DATABASE_URL not set")
    try:
        with create_engine(os.environ["DATABASE_URL"]).connect() as c:
            rows = c.execute(
                text(
                    "SELECT p.title, p.abstract, p.background, cl.text FROM patents p "
                    "JOIN claims cl ON cl.patent_id = p.id AND cl.number = 2 LIMIT 30"
                )
            ).all()
    except Exception as e:
        pytest.skip(f"database unavailable: {type(e).__name__}")
    if not rows:
        pytest.skip("no data loaded")
    for title, abstract, background, dep_claim in rows:
        _, user = md.build_prompt(title, abstract, background)
        # a dependent claim's distinctive tail must not leak into the prompt
        assert dep_claim not in user
