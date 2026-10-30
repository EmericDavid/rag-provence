"""API MediaWiki simulée pour les tests de constitution du Corpus.

La doublure répond comme l'API réelle (format JSON, formatversion=2) aux seules
requêtes que la constitution du Corpus envoie : liste des membres d'une
catégorie, informations de page (taille, dernière Révision, redirection) et
extraits en texte brut. Elle pagine ses réponses avec le mécanisme « continue »
de l'API et n'ouvre aucune connexion réseau.

Les textes des fixtures sont inventés pour les tests, ils ne sont pas extraits
de Wikipédia.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FakePage:
    title: str
    page_id: int
    revision_id: int
    text: str = ""
    # Taille du wikitexte en octets, telle que l'API la renvoie. Par défaut, la
    # taille du texte encodé en UTF-8.
    length: int | None = None
    namespace: int = 0
    redirect: bool = False
    missing: bool = False

    @property
    def size(self) -> int:
        return self.length if self.length is not None else len(self.text.encode())


@dataclass
class FakeCategory:
    subcategories: list[str] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)


class FakeMediaWiki:
    """Implémente l'interface `MediaWikiApi` de `rag_provence.corpus`."""

    def __init__(
        self,
        pages: list[FakePage],
        categories: dict[str, FakeCategory],
        *,
        members_per_response: int = 2,
        extracts_per_response: int = 2,
        reverse_listing: bool = False,
    ) -> None:
        self.pages = {page.page_id: page for page in pages}
        self.categories = categories
        self.members_per_response = members_per_response
        self.extracts_per_response = extracts_per_response
        self.reverse_listing = reverse_listing
        self.requests: list[dict[str, str]] = []

    def get(self, params: Mapping[str, str]) -> dict[str, Any]:
        self.requests.append(dict(params))
        if params.get("list") == "categorymembers":
            return self._category_members(params)
        if "extracts" in params.get("prop", ""):
            return self._extracts(params)
        if params.get("prop") == "info":
            return self._info(params)
        raise AssertionError(f"requête non prévue par la doublure : {params}")

    def _category_members(self, params: Mapping[str, str]) -> dict[str, Any]:
        title = params["cmtitle"]
        category = self.categories.get(title)
        if category is None:
            return {"query": {"categorymembers": []}}
        members: list[dict[str, Any]] = []
        wanted = params.get("cmtype", "page|subcat").split("|")
        if "subcat" in wanted:
            members += [
                {"pageid": 900000 + index, "ns": 14, "title": name}
                for index, name in enumerate(category.subcategories)
            ]
        if "page" in wanted:
            for page_id in category.pages:
                page = self.pages[page_id]
                members.append(
                    {"pageid": page.page_id, "ns": page.namespace, "title": page.title}
                )
        if self.reverse_listing:
            members.reverse()
        start = int(params.get("cmcontinue", "0"))
        end = start + self.members_per_response
        response: dict[str, Any] = {"query": {"categorymembers": members[start:end]}}
        if end < len(members):
            response["continue"] = {"cmcontinue": str(end), "continue": "-||"}
        return response

    def _info(self, params: Mapping[str, str]) -> dict[str, Any]:
        pages = [self._page_entry(int(raw)) for raw in params["pageids"].split("|")]
        return {"query": {"pages": pages}}

    def _extracts(self, params: Mapping[str, str]) -> dict[str, Any]:
        assert params.get("explaintext"), "le texte brut doit être demandé"
        ids = [int(raw) for raw in params["pageids"].split("|")]
        start = int(params.get("excontinue", "0"))
        end = start + self.extracts_per_response
        entries = []
        for index, page_id in enumerate(ids):
            entry = self._page_entry(page_id)
            page = self.pages.get(page_id)
            if page is not None and not page.missing and start <= index < end:
                entry["extract"] = page.text
            entries.append(entry)
        response: dict[str, Any] = {"query": {"pages": entries}}
        if end < len(ids):
            response["continue"] = {"excontinue": str(end), "continue": "||"}
        return response

    def _page_entry(self, page_id: int) -> dict[str, Any]:
        page = self.pages.get(page_id)
        if page is None or page.missing:
            return {"pageid": page_id, "missing": True}
        entry: dict[str, Any] = {
            "pageid": page.page_id,
            "ns": page.namespace,
            "title": page.title,
            "lastrevid": page.revision_id,
            "length": page.size,
        }
        if page.redirect:
            entry["redirect"] = True
        return entry
