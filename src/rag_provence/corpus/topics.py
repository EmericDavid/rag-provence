"""Repérage des catégories dérivées qui semblent hors sujet.

Heuristique lexicale volontairement simple : une catégorie à partir de la
profondeur 2 est signalée quand son nom ne contient aucun terme attendu. Les
termes attendus sont par défaut les mots du nom de la racine et ceux de ses
sous-catégories directes. Le résultat est une aide à la lecture (il contient des
faux positifs, par exemple des noms de communes), pas un filtre : il sert à
ajuster les racines avant le premier index.
"""

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .mediawiki import CATEGORY_PREFIX

MIN_WORD_LENGTH = 3
STOP_WORDS = frozenset(
    {"les", "des", "aux", "par", "sur", "dans", "pour", "avec", "sans", "une"}
)
# Profondeur à partir de laquelle une catégorie est évaluée.
FIRST_EVALUATED_DEPTH = 2


@dataclass(frozen=True)
class CategoryVisit:
    name: str
    depth: int
    # Nombre d'articles (espace principal) directement rattachés à la catégorie.
    article_count: int


@dataclass(frozen=True)
class SuspectCategory:
    name: str
    depth: int
    article_count: int


def significant_words(category_name: str) -> frozenset[str]:
    """Mots du nom d'une catégorie, sans accents ni majuscules."""
    bare = category_name.removeprefix(CATEGORY_PREFIX)
    decomposed = unicodedata.normalize("NFD", bare.casefold())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    words = re.split(r"[^a-z0-9]+", plain)
    return frozenset(
        w for w in words if len(w) >= MIN_WORD_LENGTH and w not in STOP_WORDS
    )


def default_expected_terms(visits: Sequence[CategoryVisit]) -> frozenset[str]:
    terms: set[str] = set()
    for visit in visits:
        if visit.depth <= 1:
            terms |= significant_words(visit.name)
    return frozenset(terms)


def find_suspect_categories(
    visits: Iterable[CategoryVisit], expected_terms: frozenset[str]
) -> tuple[SuspectCategory, ...]:
    suspects = [
        SuspectCategory(v.name, v.depth, v.article_count)
        for v in visits
        if v.depth >= FIRST_EVALUATED_DEPTH
        and not (significant_words(v.name) & expected_terms)
    ]
    return tuple(sorted(suspects, key=lambda s: (s.depth, s.name)))
