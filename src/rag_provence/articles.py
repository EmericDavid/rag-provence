"""Type commun à la constitution du Corpus et au découpage en Passages."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Article:
    """Une Révision d'un article du Corpus, avec son texte brut.

    Le texte est le texte brut renvoyé par l'API MediaWiki (extraits en texte
    brut). Les titres de sections y sont écrits sur leur propre ligne, entre
    signes égal : "== Histoire ==" pour une section, "=== Antiquité ===" pour une
    sous-section, un signe égal de plus par niveau. Le texte qui précède la
    première section est l'introduction de l'article.
    """

    title: str
    page_id: int
    revision_id: int
    text: str
