from evals.check_leakage import distribution, overlap_share

CLAIM = "a remote controller for a balloon controlling device connected to a balloon controlling device"


def test_identical_text_is_full_overlap():
    assert overlap_share(CLAIM, CLAIM) == 1.0


def test_unrelated_text_is_zero():
    assert overlap_share("we built a small handheld gadget that measures heart rate using light", CLAIM) == 0.0


def test_partial_overlap_between_zero_and_one():
    s = overlap_share("a remote controller for a balloon controlling device that we built last year", CLAIM)
    assert 0.0 < s < 1.0


def test_too_short_text_is_none():
    assert overlap_share("too short", CLAIM) is None


def test_distribution_counts_all_values():
    d = dict(distribution([0.0, 0.05, 0.2, 0.3, 0.9, 0.5]))
    assert d == {"0%": 1, ">0-10%": 1, "10-25%": 1, "25-50%": 2, ">50%": 1}
