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
