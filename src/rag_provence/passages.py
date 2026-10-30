"""Découpeur : transforme le texte d'un Article en Passages, section par section."""

import re
from dataclasses import dataclass

from rag_provence.articles import Article

INTRODUCTION_TITLE = "Introduction"

_HEADING = re.compile(r"^(={2,})\s*(.+?)\s*\1\s*$")


@dataclass(frozen=True)
class Passage:
    """Extrait d'un Article, délimité par sa structure, unité retrouvée et citée.

    `section_title` est le titre de la section, précédé de ceux de ses sections
    parentes quand il s'agit d'une sous-section ("Patrimoine > Pont").
    """

    article_title: str
    section_title: str
    page_id: int
    revision_id: int
    text: str

    @property
    def indexed_text(self) -> str:
        """Texte embeddé : titre de l'article et de la section en préfixe."""
        return f"{self.article_title} > {self.section_title}\n{self.text}"


def _sections(text: str) -> list[tuple[str, str]]:
    """Découpe le texte en couples (titre de section, corps), dans l'ordre."""
    sections: list[tuple[str, str]] = []
    path: list[tuple[int, str]] = []
    title = INTRODUCTION_TITLE
    body: list[str] = []

    def close() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append((title, content))

    for line in text.splitlines():
        heading = _HEADING.match(line.strip())
        if heading is None:
            body.append(line)
            continue
        close()
        body = []
        level = len(heading.group(1))
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, heading.group(2)))
        title = " > ".join(name for _, name in path)
    close()
    return sections


def _windows(body: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Coupe un corps de section en morceaux d'au plus `max_chars` caractères.

    Deux morceaux consécutifs se chevauchent d'environ `overlap_chars`
    caractères. Les coupures tombent de préférence sur une espace.
    """
    if len(body) <= max_chars:
        return [body]
    pieces: list[str] = []
    start = 0
    while True:
        end = start + max_chars
        if end >= len(body):
            pieces.append(body[start:].strip())
            return pieces
        cut = body.rfind(" ", start + overlap_chars + 1, end + 1)
        if cut == -1:
            cut = end
        pieces.append(body[start:cut].strip())
        # Le morceau suivant reprend les derniers caractères du précédent, en
        # commençant au début d'un mot.
        next_start = cut - overlap_chars
        while next_start < cut and not body[next_start - 1].isspace():
            next_start += 1
        start = next_start if next_start < cut else cut - overlap_chars


def split_article(
    article: Article, max_chars: int, overlap_chars: int
) -> list[Passage]:
    """Découpe un Article en Passages, en suivant ses titres de sections.

    Une section de `max_chars` caractères ou moins reste entière ; une section
    plus longue est coupée avec un chevauchement de `overlap_chars` caractères.
    La taille ne compte que le texte, pas le préfixe de titres.
    """
    return [
        Passage(
            article_title=article.title,
            section_title=section_title,
            page_id=article.page_id,
            revision_id=article.revision_id,
            text=piece,
        )
        for section_title, body in _sections(article.text)
        for piece in _windows(body, max_chars, overlap_chars)
    ]
