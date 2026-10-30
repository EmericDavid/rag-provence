"""Interface étroite vers l'API MediaWiki et suivi de la pagination.

La constitution du Corpus ne connaît que `MediaWikiApi` : une méthode qui envoie
une requête et renvoie la réponse JSON décodée. Les tests injectent une
doublure, l'adaptateur réel (`http.py`) utilise httpx.
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Protocol

CATEGORY_PREFIX = "Catégorie:"


class MediaWikiError(RuntimeError):
    """Réponse d'erreur de l'API MediaWiki ou réponse inexploitable."""


class MediaWikiApi(Protocol):
    def get(self, params: Mapping[str, str]) -> dict[str, Any]:
        """Envoie une requête GET et renvoie la réponse JSON décodée."""
        ...


def query_params(**params: str) -> dict[str, str]:
    """Paramètres communs à toutes les requêtes de lecture.

    `formatversion=2` fait renvoyer les pages sous forme de liste et les
    booléens sous forme de vrais booléens JSON.
    """
    return {"action": "query", "format": "json", "formatversion": "2", **params}


def pages_of(response: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Pages d'une réponse `action=query` (liste vide si la réponse n'en a pas)."""
    pages: list[dict[str, Any]] = response.get("query", {}).get("pages", [])
    return pages


def paginate(api: MediaWikiApi, params: Mapping[str, str]) -> Iterator[dict[str, Any]]:
    """Itère sur les réponses successives d'une requête paginée.

    Tant que l'API renvoie un bloc `continue`, ses valeurs sont ajoutées à la
    requête suivante, comme le documente MediaWiki.
    """
    extra: dict[str, str] = {}
    while True:
        response = api.get({**params, **extra})
        yield response
        continuation = response.get("continue")
        if not continuation:
            return
        following = {key: str(value) for key, value in continuation.items()}
        if following == extra:
            raise MediaWikiError("la pagination de l'API ne progresse plus")
        extra = following


def batches[T](items: Sequence[T], size: int) -> list[Sequence[T]]:
    """Découpe `items` en lots consécutifs d'au plus `size` éléments."""
    return [items[start : start + size] for start in range(0, len(items), size)]
