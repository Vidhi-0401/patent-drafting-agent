import re
from dataclasses import dataclass

import spacy

nlp = spacy.load("en_core_web_sm")
INDEF = {"a", "an"}
DEF = {"the", "said"}


@dataclass
class Issue:
    claim: int
    term: str
    kind: str


def _terms(text: str):
    """Yield (determiner, normalised noun phrase) for each noun chunk."""
    for chunk in nlp(text).noun_chunks:
        det = chunk[0].lower_ if chunk[0].lower_ in INDEF | DEF else None
        words = [t.lemma_.lower() for t in chunk if t.pos_ in ("NOUN", "PROPN", "ADJ")]
        if words:
            yield det, " ".join(words)


def check_antecedent_basis(claims: dict[int, str]) -> list[Issue]:
    issues: list[Issue] = []
    introduced: dict[int, set[str]] = {}
    for num in sorted(claims):
        text = claims[num]
        m = re.search(r"claim (\d+)", text, re.I)
        parent = int(m.group(1)) if m else None
        known = set(introduced.get(parent, set())) if parent else set()
        for det, term in _terms(text):
            if det in INDEF:
                known.add(term)
            elif det in DEF and term not in known:
                issues.append(Issue(num, term, "no_antecedent"))
        introduced[num] = known
    return issues
