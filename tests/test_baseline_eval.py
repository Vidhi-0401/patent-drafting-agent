import inspect

import pytest

from evals import baseline
from evals.make_splits import choose_dev
from evals.metrics import claim_terms, score_draft, term_support
from evals.report import fmt, ratio, ratio_ci

# ---------------------------------------------------------------- splits


def test_split_is_seeded_stratified_and_the_right_size():
    flagged = [f"f{i}" for i in range(20)]
    clean = [f"c{i}" for i in range(176)]
    dev = choose_dev(flagged, clean, 30, seed=0)
    assert len(dev) == 30
    assert len(dev & set(flagged)) == 3  # round(30 * 20/196)
    assert choose_dev(flagged, clean, 30, seed=0) == dev  # deterministic
    assert choose_dev(flagged, clean, 30, seed=1) != dev  # seed matters


def test_split_never_picks_unknown_ids():
    dev = choose_dev(["a", "b"], ["c", "d", "e", "f"], 3, seed=0)
    assert dev <= {"a", "b", "c", "d", "e", "f"} and len(dev) == 3


# ---------------------------------------------------------------- baseline parsing


def test_prompt_takes_only_the_disclosure():
    assert list(inspect.signature(baseline.build_prompt).parameters) == ["disclosure"]
    _, user = baseline.build_prompt("A gadget that measures heart rate.")
    assert "A gadget that measures heart rate." in user


def test_parse_draft_accepts_fenced_json_and_numbers_claims():
    raw = '```json\n{"independent_claim": "1. A device comprising a sensor.", "dependent_claims": ["2. The device of claim 1, wherein the sensor is optical.", "The device of claim 1, further comprising a lamp."], "description": "A device has a sensor."}\n```'
    claims = baseline.build_claims(baseline.parse_draft(raw))
    assert claims == {
        1: "A device comprising a sensor.",
        2: "The device of claim 1, wherein the sensor is optical.",
        3: "The device of claim 1, further comprising a lamp.",
    }


def test_parse_draft_rejects_bad_output():
    with pytest.raises(Exception):
        baseline.parse_draft("not json")
    with pytest.raises(Exception):
        baseline.parse_draft('{"independent_claim": "x"}')


# ---------------------------------------------------------------- metrics

CLAIMS = {
    1: "A device comprising a sensor and a processor coupled to the sensor.",
    2: "The device of claim 1, wherein the lamp is on.",  # 'lamp' has no antecedent
    3: "A device with a display.",  # dependent slot that cites no earlier claim
}
DESC = "The device has an optical sensor and a processor. The processor reads the sensor signal."


def test_score_counts_antecedent_and_dependency_errors():
    m = score_draft(CLAIMS, DESC)
    assert m["n_claims"] == 3 and m["n_dependent"] == 2
    assert m["antecedent_errors"] == 1 and m["claims_with_error"] == 1
    assert m["dependency_errors"] == 1  # claim 3 cites no earlier claim


def test_term_support_strict_vs_lenient():
    terms = claim_terms({1: "A device comprising a sensor signal and a display."})
    total, strict, lenient = term_support(terms, DESC)
    assert total >= 3
    assert strict >= 1  # "sensor signal" appears contiguously
    assert lenient >= strict
    assert strict < total  # "display" is not in the description


def test_clean_draft_has_perfect_support_and_no_errors():
    claims = {1: "A device comprising a sensor.", 2: "The device of claim 1, wherein the sensor is optical."}
    m = score_draft(claims, "The device includes an optical sensor.")
    assert m["antecedent_errors"] == 0 and m["dependency_errors"] == 0
    assert m["terms_supported_strict"] == m["terms_total"]


# ---------------------------------------------------------------- report maths


def test_report_ratio_and_ci():
    rows = [{"m": {"a": 1, "b": 10}}, {"m": {"a": 3, "b": 10}}, {"m": {"a": 2, "b": 20}}]
    assert ratio(rows, "a", "b") == pytest.approx(6 / 40)
    lo, hi = ratio_ci(rows, "a", "b")
    assert lo <= 6 / 40 <= hi
    assert ratio_ci(rows[:1], "a", "b") is None
    assert fmt(0.5, "pct") == "50.0%" and fmt(None) == "-"
