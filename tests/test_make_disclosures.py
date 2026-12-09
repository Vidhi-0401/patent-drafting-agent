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


GOOD = "\n\n".join(f"{h}\nText." for h in md.HEADINGS)


def test_prompt_version_and_instruction():
    assert md.PROMPT_VERSION == "disclosure-v3"
    _, user = md.build_prompt("T", "A.", "B.")
    assert "Do not just restate the abstract's steps in the same order." in user
    for h in md.HEADINGS:
        assert h in user


def test_format_accepts_plain_headings():
    assert md.format_problems(GOOD) == []


def test_format_rejects_markdown_preamble_and_leaks():
    assert md.format_problems("**INVENTION DISCLOSURE**\n" + GOOD)
    assert md.format_problems("Here is the disclosure:\n" + GOOD)
    assert md.format_problems(GOOD + "\nABSTRACT: foo")
    assert md.format_problems(GOOD.replace("2. Our solution", "### 2. Our solution"))


def test_extra_heading_words_accepted_and_normalized():
    text_in = GOOD.replace("4. Variations", "4. Variations and alternatives")
    assert md.format_problems(text_in) == []
    assert md.normalize_headings(text_in) == GOOD
    # a sentence that merely starts with the heading text is not a heading
    assert md.normalize_headings(GOOD + "\n4. Variations are many, and this is long enough to be a sentence of text.") .endswith("long enough to be a sentence of text.")


def test_prompt_forbids_eg_and_format_rejects_it():
    _, user = md.build_prompt("T", "A.", "B.")
    assert "State concrete values directly" in user and 'do not write "e.g."' in user
    assert md.format_problems(GOOD.replace("Text.", "A tube, e.g. steel.", 1)) == ["e.g./i.e."]
    assert md.format_problems(GOOD.replace("Text.", "A tube, i.e. steel.", 1)) == ["e.g./i.e."]
