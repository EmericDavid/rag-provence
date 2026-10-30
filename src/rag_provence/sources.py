"""Assemblage des Sources citées à partir de la réponse du générateur."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import quote

from rag_provence.passages import Passage

WIKIPEDIA_FR = "https://fr.wikipedia.org"

# Un marqueur [n], ou plusieurs numéros dans les mêmes crochets : [1, 2], [1,2], [1 ; 2].
# La forme [1][2] est lue comme deux marqueurs.
_MARKER = re.compile(r"(\s?)\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")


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
    numéro est retiré du texte. Les formes « [1, 2] » sont lues numéro par numéro
    et réécrites « [1] [2] ». Les Sources sont uniques et classées par numéro.
    """
    cited: set[int] = set()

    def keep_or_drop(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.findall(r"\d+", match.group(2))]
        valid = [n for n in numbers if 1 <= n <= len(passages)]
        cited.update(valid)
        if not valid:
            return ""
        return match.group(1) + " ".join(f"[{n}]" for n in valid)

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
