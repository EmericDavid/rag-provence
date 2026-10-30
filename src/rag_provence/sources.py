"""Assemblage des Sources citées à partir de la réponse du générateur."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import quote

from rag_provence.passages import Passage

WIKIPEDIA_FR = "https://fr.wikipedia.org"

_MARKER = re.compile(r"(\s?)\[(\d+)\]")


@dataclass(frozen=True)
class CitedSource:
    """Passage cité, avec le lien vers son article et vers sa Révision."""

    number: int
    article_title: str
    section_title: str
    article_url: str
    revision_id: int
    permalink: str


def article_url(title: str) -> str:
    return f"{WIKIPEDIA_FR}/wiki/{quote(title.replace(' ', '_'))}"


def permalink(title: str, revision_id: int) -> str:
    return (
        f"{WIKIPEDIA_FR}/w/index.php?title={quote(title.replace(' ', '_'))}"
        f"&oldid={revision_id}"
    )


def cite_sources(
    answer: str, passages: Sequence[Passage]
) -> tuple[str, list[CitedSource]]:
    """Lit les numéros [n] de la réponse et construit les Sources citées.

    Le Passage de rang i (en partant de 0) porte le numéro i + 1. Un numéro qui
    ne correspond à aucun Passage fourni n'est pas une Source citée et son
    marqueur est retiré du texte. Les Sources sont uniques et classées par numéro.
    """
    cited: set[int] = set()

    def keep_or_drop(match: re.Match[str]) -> str:
        number = int(match.group(2))
        if 1 <= number <= len(passages):
            cited.add(number)
            return match.group(0)
        return ""

    cleaned = _MARKER.sub(keep_or_drop, answer)
    sources = [
        CitedSource(
            number=number,
            article_title=passages[number - 1].article_title,
            section_title=passages[number - 1].section_title,
            article_url=article_url(passages[number - 1].article_title),
            revision_id=passages[number - 1].revision_id,
            permalink=permalink(
                passages[number - 1].article_title, passages[number - 1].revision_id
            ),
        )
        for number in sorted(cited)
    ]
    return cleaned, sources
