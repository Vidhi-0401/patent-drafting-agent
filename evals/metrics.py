"""Deterministic metrics for a drafted claim set + description. No LLM involved.

  antecedent_errors / claims_with_error   from checkers.antecedent.check_antecedent_basis
  dependency_errors                       a dependent claim that does not cite an earlier claim
  terms_total / terms_supported_*         claim terms found in the description:
       strict   the term's words appear as a contiguous run of lemmas in the description
       lenient  every word of the term appears somewhere in the description
  claim counts

Raw counts are returned (not rates) so a report can pool them across patents.
"""

from checkers.antecedent import (
    ALL_FIXES,
    EXEMPT_HEADS,
    _parse,
    _words_and_head,
    check_antecedent_basis,
    nlp,
    referenced_claims,
)


def claim_terms(claims: dict[int, str]) -> set[tuple[str, ...]]:
    """Distinct noun-phrase terms used in the claims (ordinals/quantifiers dropped, lemmatised)."""
    terms: set[tuple[str, ...]] = set()
    for text in claims.values():
        for chunk in _parse(text):
            words, head = _words_and_head(chunk.toks, ALL_FIXES)
            if not words or head in EXEMPT_HEADS:
                continue
            terms.add(tuple(words))
    return terms


def description_lemmas(description: str) -> list[str]:
    return [t.lemma_.lower() for t in nlp(description) if t.is_alpha]


def _contains_run(seq: list[str], run: tuple[str, ...]) -> bool:
    n = len(run)
    return any(tuple(seq[i : i + n]) == run for i in range(len(seq) - n + 1))


def term_support(terms: set[tuple[str, ...]], description: str) -> tuple[int, int, int]:
    """(total, strict-supported, lenient-supported)."""
    lemmas = description_lemmas(description)
    vocab = set(lemmas)
    strict = sum(1 for t in terms if _contains_run(lemmas, t))
    lenient = sum(1 for t in terms if all(w in vocab for w in t))
    return len(terms), strict, lenient


def score_draft(claims: dict[int, str], description: str) -> dict:
    issues = check_antecedent_basis(claims)
    dependency_errors = 0
    for n, text in claims.items():
        if n == 1:
            continue  # the independent claim
        refs = [r for r in referenced_claims(text) if r < n]
        if not refs:
            dependency_errors += 1
    total, strict, lenient = term_support(claim_terms(claims), description)
    return {
        "n_claims": len(claims),
        "n_independent": 1,
        "n_dependent": len(claims) - 1,
        "antecedent_errors": len(issues),
        "claims_with_error": len({i.claim for i in issues}),
        "dependency_errors": dependency_errors,
        "terms_total": total,
        "terms_supported_strict": strict,
        "terms_supported_lenient": lenient,
        "description_words": len(description.split()),
    }
