"""Deterministic antecedent-basis checker for patent claims.

A claim term introduced with "a/an" (or a bare plural / "at least one ...") may later be
referred to with "the/said". A definite term with no earlier introduction is an error.

Each improvement over the naive v0 checker is a named switch in FIXES so its effect on
real, human-written claims can be measured on its own (see evals/stress_checker.py):

  head_match    "the method" is supported by "a feature point identification method":
                match on the head noun, or on the words after dropping ordinals/quantifiers
  bare_nouns    bare plurals and mass nouns introduce a term ("electrodes ... the electrodes")
  quantifiers   "at least one X", "one or more X", "two X" introduce; "each/its/such" are not checked
  exempt_heads  "the claim", "the steps of", "the same" ... and generic preamble subjects
                ("The apparatus of claim 1") are not flagged
  multi_parent  "claims 1 or 2", "claims 1-3": terms are inherited from every referenced claim
  missed_indef  "an implant having a face": spaCy's chunker sometimes skips the noun; "a/an" still introduces it
  inherent      "the length of X", "the distal end", "the surface": inherent properties/parts are accepted
                without an explicit antecedent
  preamble_subject  the subject of a dependent claim ("The medical device of claim 23") is tied to its
                parent by "of claim N"; drafters often rename it ("device" for "apparatus"), so it is not flagged
  transition    "the method comprising": claim transition words are never part of a noun phrase
  anatomy       "the femur", "the body", "the skin": anatomy is taken as given in medical claims
  possessive    "the patient's femur" needs an antecedent for "patient", not for "patient femur"
  root_fallback a noun spaCy mis-tags (VERB/X) still introduces/refers to a term instead of vanishing

Optional, NOT in ALL_FIXES because it trades recall for precision:
  loose_match   "the surgical instrument moves" is supported if any noun in it is already known
"""

import re
from dataclasses import dataclass
from functools import lru_cache

import spacy

nlp = spacy.load("en_core_web_sm", disable=["ner"])

ALL_FIXES = frozenset({"head_match", "bare_nouns", "quantifiers", "exempt_heads", "multi_parent", "possessive", "root_fallback", "missed_indef", "inherent", "preamble_subject", "anatomy", "transition"})
LOOSE_FIXES = ALL_FIXES | {"loose_match"}
NO_FIXES: frozenset = frozenset()

INDEF = {"a", "an"}
DEF = {"the", "said"}
QUANT_FIRST = {
    "one", "two", "three", "four", "five", "six", "another", "several", "multiple", "plurality",
    "pair", "series", "set", "number", "some", "many", "least", "more",
}
NEUTRAL = {"each", "every", "any", "both", "all", "such", "its", "their", "his", "her", "this", "that", "these", "those"}
# words that qualify a noun but do not name the thing
MODS = {
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "least", "one", "more", "two", "three", "four", "several", "multiple", "plurality", "pair", "series",
    "respective", "additional", "other", "another", "same", "such", "corresponding", "further", "various",
}
EXEMPT_HEADS = {
    "claim", "step", "same", "other", "following", "foregoing", "preceding", "above", "like",
    "invention", "embodiment", "disclosure", "former", "latter", "remainder", "rest",
    "group", "basis", "result", "absence", "event",  # idioms: "selected from the group", "on the basis of"
}
INHERENT_HEADS = {
    "length", "width", "height", "thickness", "depth", "diameter", "circumference", "radius", "surface",
    "end", "side", "axis", "center", "centre", "position", "direction", "shape", "size", "weight",
    "volume", "area", "portion", "periphery", "interior", "exterior", "wall", "sidewall", "edge", "use",
}
ANATOMY_HEADS = {
    "body", "bone", "femur", "tibia", "fibula", "humerus", "spine", "skull", "heart", "brain", "eye", "skin",
    "lung", "liver", "kidney", "artery", "vein", "muscle", "tendon", "joint", "knee", "hip", "shoulder",
    "tissue", "organ", "vessel", "cornea", "retina", "fundus", "sternum", "rib", "chest", "abdomen", "limb",
}
TRANSITION = {
    "comprise", "comprising", "comprises", "include", "including", "includes", "have", "having", "has",
    "consist", "consisting", "contain", "containing", "contains", "correspond", "corresponding", "satisfy",
    "satisfie", "satisfies", "characterize", "characterized", "wherein", "whereby",
}
GENERIC_PREAMBLE = {
    "apparatus", "device", "system", "method", "process", "assembly", "product", "kit", "medium", "article",
    "machine", "instrument", "tool", "arrangement", "structure", "composition", "program",
}

_REF = re.compile(
    r"\bclaims?\s+(\d+)(?:\s*(?:-|to|through)\s*(\d+))?((?:\s*(?:,|or|and)\s*(?:claim\s+)?\d+)*)", re.I
)
_FIRST_REF = re.compile(r"claim (\d+)", re.I)


@dataclass
class Issue:
    claim: int
    term: str
    kind: str


@dataclass(frozen=True)
class _Chunk:
    start: int
    toks: tuple  # ((lower, lemma, pos), ...)
    fallback: bool = False  # built by the missed-"a/an" fallback, not by spaCy's noun chunker


@lru_cache(maxsize=None)
def _parse(text: str) -> tuple[_Chunk, ...]:
    # "said X" is a definite reference, but spaCy tags "said" as a verb and drops it from the noun chunk,
    # which turns "said processor" into an *introduction*. Rewrite it to "the " (same length, so offsets hold).
    doc = nlp(re.sub(r"\bsaid\b", "the ", text, flags=re.I))
    out = [_Chunk(c.start_char, tuple((t.lower_, t.lemma_.lower(), t.pos_) for t in c), False) for c in doc.noun_chunks]
    covered = {t.i for c in doc.noun_chunks for t in c}
    for t in doc:
        if t.lower_ in INDEF and t.i not in covered and t.i + 1 < len(doc):
            nxt = doc[t.i + 1]
            if nxt.is_alpha and nxt.i not in covered:
                out.append(_Chunk(t.idx, ((t.lower_, t.lemma_.lower(), "DET"), (nxt.lower_, nxt.lemma_.lower(), "NOUN")), True))
    out.sort(key=lambda c: c.start)
    return tuple(out)


def _kind(lw: list[str], fixes) -> str:
    first = lw[0]
    if first in DEF:
        return "def"
    if "quantifiers" in fixes:
        if first in NEUTRAL:
            return "neutral"
        if first in INDEF or first in QUANT_FIRST or lw[:2] in (["at", "least"], ["one", "or"]):
            return "indef"
    elif first in INDEF:
        return "indef"
    return "bare"


def _words_and_head(toks, fixes) -> tuple[list[str], str | None]:
    words, head, verbish = [], None, []
    for low, lemma, pos in toks:
        if "possessive" in fixes and low in ("'s", "’s", "'", "’"):
            break  # "the patient's femur": only the possessor needs an antecedent
        if "transition" in fixes and (low in TRANSITION or lemma in TRANSITION):
            continue
        if pos not in ("NOUN", "PROPN", "ADJ"):
            if "root_fallback" in fixes and pos in ("VERB", "X", "AUX") and low not in MODS and low.isalpha():
                verbish.append(lemma)
            continue
        if "head_match" in fixes and low in MODS:
            continue
        words.append(lemma)
        if pos in ("NOUN", "PROPN"):
            head = lemma
    if head is None and verbish and "root_fallback" in fixes:
        words, head = words + verbish[-1:], verbish[-1]  # a mis-tagged noun, e.g. "an implant having ..."
    if head is None and words:
        head = words[-1]
    return words, head


def referenced_claims(text: str, fixes=ALL_FIXES) -> list[int]:
    """Claim numbers this claim depends on ("of claim 1", "claims 1 or 2", "claims 1-3")."""
    if "multi_parent" not in fixes:
        m = _FIRST_REF.search(text)
        return [int(m.group(1))] if m else []
    out: list[int] = []
    for m in _REF.finditer(text):
        lo = int(m.group(1))
        out.append(lo)
        if m.group(2):
            hi = int(m.group(2))
            out.extend(range(lo + 1, min(hi, lo + 50) + 1))
        out.extend(int(n) for n in re.findall(r"\d+", m.group(3) or ""))
    return sorted(set(out))


class _Known:
    def __init__(self):
        self.strs: set[str] = set()
        self.word_sets: list[frozenset] = []
        self.heads: set[str] = set()

    def copy(self) -> "_Known":
        k = _Known()
        k.strs, k.word_sets, k.heads = set(self.strs), list(self.word_sets), set(self.heads)
        return k

    def update(self, other: "_Known") -> None:
        self.strs |= other.strs
        self.word_sets += other.word_sets
        self.heads |= other.heads

    def add(self, words, head) -> None:
        self.strs.add(" ".join(words))
        self.word_sets.append(frozenset(words))
        if head:
            self.heads.add(head)

    def supports(self, words, head, fixes) -> bool:
        if "head_match" not in fixes:
            return " ".join(words) in self.strs
        ws = frozenset(words)
        if head in self.heads or any(ws <= k for k in self.word_sets):
            return True
        return "loose_match" in fixes and any(w in k for w in words for k in self.word_sets)


def check_antecedent_basis(claims: dict[int, str], fixes: frozenset = ALL_FIXES) -> list[Issue]:
    issues: list[Issue] = []
    introduced: dict[int, _Known] = {}
    for num in sorted(claims):
        text = claims[num]
        parents = [p for p in referenced_claims(text, fixes) if p in introduced and p < num]
        known = _Known()
        for p in parents:
            known.update(introduced[p])
        ref = (_REF if "multi_parent" in fixes else _FIRST_REF).search(text)
        ref_pos = ref.start() if (parents and ref) else -1
        for chunk in _parse(text):
            if chunk.fallback and "missed_indef" not in fixes:
                continue
            lw = [t[0] for t in chunk.toks]
            kind = _kind(lw, fixes)
            words, head = _words_and_head(chunk.toks, fixes)
            if not words:
                continue
            if kind == "indef" or (kind == "bare" and "bare_nouns" in fixes):
                known.add(words, head)
            elif kind == "def":
                if known.supports(words, head, fixes):
                    continue
                if "exempt_heads" in fixes:
                    if head in EXEMPT_HEADS:
                        continue
                    if 0 <= chunk.start < ref_pos and head in GENERIC_PREAMBLE:
                        continue  # "The apparatus of claim 1": subject of a dependent claim
                if "preamble_subject" in fixes and 0 <= chunk.start < ref_pos:
                    continue
                if "inherent" in fixes and head in INHERENT_HEADS:
                    continue
                if "anatomy" in fixes and head in ANATOMY_HEADS:
                    continue
                issues.append(Issue(num, " ".join(words), "no_antecedent"))
        introduced[num] = known
    return issues
