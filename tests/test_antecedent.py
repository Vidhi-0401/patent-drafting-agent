from checkers.antecedent import check_antecedent_basis


def test_flags_missing_antecedent():
    claims = {1: "A device comprising a sensor, wherein the processor reads the sensor."}
    issues = check_antecedent_basis(claims)
    assert [i.term for i in issues] == ["processor"]


def test_clean_claim_has_no_issues():
    claims = {1: "A device comprising a sensor and a processor, the processor reading the sensor."}
    assert check_antecedent_basis(claims) == []


def test_dependent_inherits_terms():
    claims = {
        1: "A device comprising a sensor.",
        2: "The device of claim 1, wherein the sensor is optical.",
    }
    assert check_antecedent_basis(claims) == []


# ---- one test per fix: flagged without the fix, clean with it (see checkers/antecedent.py) ----
import pytest  # noqa: E402

from checkers.antecedent import ALL_FIXES, NO_FIXES, _words_and_head  # noqa: E402

CASES = {
    # name: (claims, fixes that must be ON for the "without" run, extra fix under test, expected flagged term)
    "head_match": (
        {1: "A surgical device comprising a first cutting plane.",
         2: "The device of claim 1, wherein the plane is flat."},
        NO_FIXES, "plane"),
    "bare_nouns": (
        {1: "A system comprising electrodes and a controller.",
         2: "The system of claim 1, wherein the electrodes are coated."},
        ALL_FIXES - {"bare_nouns"}, "electrode"),
    "quantifiers": (
        {1: "A device comprising at least one sensor, wherein the at least one sensor is optical."},
        ALL_FIXES - {"quantifiers", "bare_nouns"}, "sensor"),
    "exempt_heads": (
        {1: "A method comprising selecting a drug from the group consisting of aspirin and ibuprofen."},
        ALL_FIXES - {"exempt_heads"}, "group"),
    "multi_parent": (
        {1: "A device comprising a sensor.",
         2: "The device of claim 1 comprising a lamp.",
         3: "The device of claims 1 or 2, wherein the lamp is on."},
        ALL_FIXES - {"multi_parent"}, "lamp"),
    "possessive": (
        {1: "A method comprising placing a sensor on a patient and moving the patient's wrist."},
        ALL_FIXES - {"possessive"}, "patient wrist"),
    "missed_indef": (
        {1: "An apparatus, comprising: an implant having a face, and an interface, the implant configured to receive a fastener."},
        ALL_FIXES - {"missed_indef"}, "implant"),
    "inherent": (
        {1: "A device comprising a spacer, wherein the length of the spacer is short."},
        ALL_FIXES - {"inherent"}, "length"),
    "preamble_subject": (
        {1: "A surgical tool comprising a handle.",
         2: "The medical widget of claim 1, wherein the handle is long."},
        ALL_FIXES - {"preamble_subject"}, "medical widget"),
    "anatomy": (
        {1: "A method comprising cutting the femur."},
        ALL_FIXES - {"anatomy"}, "femur"),
    "transition": (
        {1: "A method for assembling a unit, the method comprising: providing a part."},
        ALL_FIXES - {"transition"}, "method"),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_fix_removes_a_false_positive(name):
    claims, without, term = CASES[name]
    before = check_antecedent_basis(claims, without)
    assert any(term in i.term for i in before), f"expected '{term}' flagged without {name}: {before}"
    assert check_antecedent_basis(claims, without | {name}) == []


def test_generic_preamble_subject_is_exempt():
    claims = {1: "A surgical tool comprising a handle.", 2: "The apparatus of claim 1, wherein the handle is long."}
    without = ALL_FIXES - {"exempt_heads", "preamble_subject"}
    assert [i.term for i in check_antecedent_basis(claims, without)] == ["apparatus"]
    assert check_antecedent_basis(claims, without | {"exempt_heads"}) == []


def test_root_fallback_keeps_a_mistagged_noun():
    toks = (("an", "an", "DET"), ("implant", "implant", "VERB"))
    assert _words_and_head(toks, NO_FIXES) == ([], None)
    assert _words_and_head(toks, frozenset({"root_fallback"})) == (["implant"], "implant")


def test_root_fallback_does_not_override_a_real_noun_head():
    toks = (("the", "the", "DET"), ("method", "method", "NOUN"), ("moves", "move", "VERB"))
    assert _words_and_head(toks, ALL_FIXES)[1] == "method"


def test_all_fixes_still_catch_genuine_errors():
    claims = {1: "A device comprising a sensor.", 2: "The device of claim 1, wherein the processor reads the sensor."}
    assert [i.term for i in check_antecedent_basis(claims, ALL_FIXES)] == ["processor"]
    # a term only introduced in a sibling claim is not available
    claims = {1: "A device comprising a sensor.", 2: "The device of claim 1, comprising a lamp.",
              3: "The device of claim 1, wherein the lamp is on."}
    assert [i.term for i in check_antecedent_basis(claims, ALL_FIXES)] == ["lamp"]


def test_valid_claim_set_is_clean():
    claims = {1: "A device comprising a sensor and a processor coupled to the sensor.",
              2: "The device of claim 1, wherein the sensor is optical.",
              3: "The device of claim 2, wherein the processor determines a rate from the sensor."}
    assert check_antecedent_basis(claims) == []


def test_said_is_a_definite_reference():
    ok = {1: "A device comprising a sensor, wherein said sensor is optical."}
    bad = {1: "A device comprising a sensor, wherein said processor reads the sensor."}
    assert check_antecedent_basis(ok) == []
    assert [i.term for i in check_antecedent_basis(bad)] == ["processor"]


def test_plural_introduction_supports_singular_and_plural_references():
    claims = {1: "A system comprising a plurality of sensors, wherein the sensor is optical and the sensors are coupled."}
    assert check_antecedent_basis(claims) == []


def test_one_or_more_introduces():
    claims = {1: "A system comprising one or more processors, wherein the processors read a signal from a sensor.",
              2: "The system of claim 1, wherein the one or more processors are coupled to the sensor."}
    assert check_antecedent_basis(claims) == []
