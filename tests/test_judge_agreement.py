import json
from types import SimpleNamespace

import pytest

from evals import judge
from evals.agreement import cohen_kappa, interpret, kappa_ci
from evals.judge import COVERAGE_LABELS, EXTRA_LABELS, MatchResult, coverage_bin, extra_bin, judge_pair, score_match


class FakeLLM:
    """Returns canned responses in order; records prompts."""

    model = "fake-judge"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def complete(self, system, user, **kw):
        self.prompts.append(user)
        text = self.responses.pop(0)
        return SimpleNamespace(text=text if isinstance(text, str) else json.dumps(text), tokens_in=10, tokens_out=5, cached=False)


REF = ["a sensor", "a processor", "a display"]
GEN = ["a sensor", "a processor coupled to the sensor", "a lamp", "a housing"]


def _match(**over):
    base = {
        "reference": [
            {"id": "R1", "status": "present", "generated_id": "G1"},
            {"id": "R2", "status": "present", "generated_id": "G2", "narrower": True},
            {"id": "R3", "status": "absent"},
        ],
        "extra_generated": ["G3"],  # the model forgot G4
    }
    base.update(over)
    return MatchResult.model_validate(base)


# ---------------------------------------------------------------- scoring


def test_coverage_and_extras_are_derived_from_the_matches():
    r = score_match(REF, GEN, _match())
    assert (r["n_present"], r["n_partial"], r["n_absent"]) == (2, 0, 1)
    assert r["coverage_strict"] == pytest.approx(2 / 3)
    assert r["n_extra"] == 2 and r["extra"] == ["G3", "G4"]  # G4 is extra even though the model did not list it
    assert r["extra_share"] == 0.5
    assert r["extra_list_disagreement"] == 1  # the model's own list disagreed with the derived one
    assert r["n_narrower"] == 1


def test_partial_counts_half_in_the_score_but_not_in_strict_coverage():
    m = _match(reference=[{"id": "R1", "status": "partial", "generated_id": "G1"},
                          {"id": "R2", "status": "present", "generated_id": "G2"},
                          {"id": "R3", "status": "absent"}])
    r = score_match(REF, GEN, m)
    assert r["coverage_strict"] == pytest.approx(1 / 3)
    assert r["coverage_score"] == pytest.approx(0.5)


def test_missing_reference_element_counts_as_absent():
    m = _match(reference=[{"id": "R1", "status": "present", "generated_id": "G1"}])
    r = score_match(REF, GEN, m)
    assert r["n_absent"] == 2 and r["n_present"] == 1


def test_match_citing_an_unknown_generated_element_gets_no_extra_credit():
    m = _match(reference=[{"id": "R1", "status": "present", "generated_id": "G9"},
                          {"id": "R2", "status": "absent", "generated_id": "G2"},  # absent: citation ignored
                          {"id": "R3", "status": "absent"}])
    r = score_match(REF, GEN, m)
    assert r["extra"] == ["G1", "G2", "G3", "G4"]  # nothing was validly used


def test_ids_are_case_and_space_tolerant():
    m = _match(reference=[{"id": " r1 ", "status": "present", "generated_id": " g1 "}])
    assert score_match(REF, GEN, m)["n_present"] == 1


def test_bins_and_boundaries():
    assert [coverage_bin(x) for x in (1.0, 0.75, 0.74, 0.40, 0.39, 0.0)] == ["high", "high", "medium", "medium", "low", "low"]
    assert [extra_bin(x) for x in (0.0, 0.24, 0.25, 0.60, 0.61, 1.0)] == ["little", "little", "some", "some", "most", "most"]


# ---------------------------------------------------------------- judge_pair end to end (fake LLM)


def test_judge_pair_runs_three_calls_and_records_model_and_version():
    llm = FakeLLM([{"elements": REF}, {"elements": GEN}, {"reference": [x.model_dump() for x in _match().reference],
                                                          "extra_generated": ["G3"]}])
    res, steps = judge_pair(llm, "REAL CLAIM TEXT", "GENERATED CLAIM TEXT")
    assert [s["name"] for s in steps] == ["judge_extract_reference", "judge_extract_generated", "judge_match"]
    assert res["model"] == "fake-judge" and res["prompt_version"] == judge.JUDGE_VERSION
    assert res["coverage_bin"] == "medium" and res["extra_bin"] == "some"
    # extraction of each claim never sees the other claim
    assert "GENERATED CLAIM TEXT" not in llm.prompts[0] and "REAL CLAIM TEXT" not in llm.prompts[1]
    # the matcher sees both
    assert "REAL CLAIM TEXT" in llm.prompts[2] and "GENERATED CLAIM TEXT" in llm.prompts[2]


def test_unparseable_output_is_retried_and_every_attempt_recorded():
    llm = FakeLLM(["not json", {"elements": REF}, {"elements": GEN},
                   {"reference": [x.model_dump() for x in _match().reference]}])
    _, steps = judge_pair(llm, "r", "g")
    assert len(steps) == 4 and "parse_error" in steps[0]["output"]


def test_judge_gives_up_after_repeated_garbage():
    llm = FakeLLM(["x", "y", "z"])
    with pytest.raises(ValueError):
        judge_pair(llm, "r", "g")


def test_empty_extraction_is_an_error():
    llm = FakeLLM([{"elements": []}] * 3)
    with pytest.raises(ValueError):
        judge_pair(llm, "r", "g")


# ---------------------------------------------------------------- Cohen's kappa


def test_kappa_known_value():
    # po = 3/4, pe = 1/2 -> kappa = 0.5
    assert cohen_kappa(["yes", "yes", "no", "no"], ["yes", "no", "no", "no"], ["no", "yes"]) == pytest.approx(0.5)


def test_kappa_perfect_and_chance_level():
    labs = ["low", "medium", "high"]
    a = ["low", "medium", "high", "medium"]
    assert cohen_kappa(a, a, labs) == pytest.approx(1.0)
    assert cohen_kappa(["low", "high"], ["high", "low"], labs) < 0  # systematic disagreement


def test_kappa_is_zero_when_one_rater_never_varies_and_undefined_when_both_are_constant():
    # a constant rater carries no information: agreement is no better than chance
    assert cohen_kappa(["low"] * 4, ["low", "medium", "low", "high"], COVERAGE_LABELS) == pytest.approx(0.0)
    # both raters used one identical label: the denominator is 0, so kappa is undefined
    assert cohen_kappa(["low"] * 4, ["low"] * 4, COVERAGE_LABELS) is None


def test_weighted_kappa_forgives_near_misses_more_than_far_misses():
    labs = COVERAGE_LABELS
    human = ["low", "medium", "high", "medium", "low", "high"]
    near = ["medium", "medium", "high", "high", "low", "high"]  # off by one bin
    far = ["high", "medium", "low", "medium", "high", "low"]  # off by two bins
    assert cohen_kappa(human, near, labs, "linear") > cohen_kappa(human, near, labs)
    assert cohen_kappa(human, far, labs, "linear") < cohen_kappa(human, near, labs, "linear")


def test_kappa_ci_brackets_the_estimate_and_is_seeded():
    labs = EXTRA_LABELS
    h = ["little", "some", "most", "some", "little", "most", "some", "little", "some", "most"] * 3
    j = ["little", "some", "most", "most", "little", "most", "some", "some", "some", "most"] * 3
    k = cohen_kappa(h, j, labs, "linear")
    lo, hi = kappa_ci(h, j, labs, "linear")
    assert lo <= k <= hi and kappa_ci(h, j, labs, "linear") == (lo, hi)


def test_interpretation_bands():
    assert [interpret(x) for x in (-0.1, 0.1, 0.3, 0.5, 0.7, 0.9, None)] == [
        "poor", "slight", "fair", "moderate", "substantial", "almost perfect", "undefined"]


def test_disagreements_are_listed_largest_gap_first(capsys):
    from evals.agreement import show_disagreements

    j = {"n_present": 1, "n_partial": 0, "n_absent": 4, "n_ref_elements": 5, "n_extra": 2, "n_gen_elements": 6}
    judged = {"A": j, "B": j, "C": j}
    cases = [("A", "high", "high", ""), ("B", "high", "low", "my note"), ("C", "medium", "high", "")]
    show_disagreements("element coverage", cases, COVERAGE_LABELS, judged)
    out = capsys.readouterr().out
    assert "2 of 3 items differ" in out
    assert out.index("B:") < out.index("C:")  # B is a 2-bin gap, C only 1
    assert "A:" not in out and "my note" in out and "gap 2 bins" in out
