"""Téléchargement du texte brut des Révisions listées par un Manifeste."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..articles import Article
from .manifest import Manifest, ManifestEntry
from .mediawiki import MediaWikiApi, batches, pages_of, paginate, query_params
from .storage import save_article, stored_revision

# Limite de l'API pour les extraits sur la page entière (pas seulement
# l'introduction) : 20 pages par requête.
EXTRACT_BATCH_SIZE = 20


@dataclass(frozen=True)
class DownloadReport:
    saved: int
    already_present: int
    # Titres des entrées du Manifeste qui n'ont pas pu être écrites, par cause.
    revision_changed: tuple[str, ...]
    missing: tuple[str, ...]
    redirected: tuple[str, ...]
    without_text: tuple[str, ...]


def download_texts(
    api: MediaWikiApi, manifest: Manifest, data_dir: Path
) -> DownloadReport:
    """Écrit dans `data_dir` le texte de chaque Révision du Manifeste.

    La liste du Manifeste n'est jamais modifiée. L'API d'extraits ne renvoie que
    la dernière Révision d'une page : si elle diffère de celle du Manifeste, le
    texte n'est pas écrit (il ne correspondrait pas à la Révision listée) et
    l'article est signalé dans le rapport.
    """
    pending: list[ManifestEntry] = []
    already_present = 0
    for entry in manifest.entries:
        if stored_revision(data_dir, entry.page_id) == entry.revision_id:
            already_present += 1
        else:
            pending.append(entry)

    saved = 0
    revision_changed: list[str] = []
    missing: list[str] = []
    redirected: list[str] = []
    without_text: list[str] = []
    for batch in batches(pending, EXTRACT_BATCH_SIZE):
        pages = _fetch_extracts(api, [entry.page_id for entry in batch])
        for entry in batch:
            page = pages.get(entry.page_id)
            if page is None or page.get("missing"):
                missing.append(entry.title)
            elif page.get("redirect"):
                redirected.append(entry.title)
            elif page.get("lastrevid") != entry.revision_id:
                revision_changed.append(entry.title)
            elif not page.get("extract"):
                without_text.append(entry.title)
            else:
                save_article(
                    data_dir,
                    Article(
                        title=entry.title,
                        page_id=entry.page_id,
                        revision_id=entry.revision_id,
                        text=page["extract"],
                    ),
                )
                saved += 1

    return DownloadReport(
        saved=saved,
        already_present=already_present,
        revision_changed=tuple(revision_changed),
        missing=tuple(missing),
        redirected=tuple(redirected),
        without_text=tuple(without_text),
    )


def _fetch_extracts(api: MediaWikiApi, page_ids: list[int]) -> dict[int, dict[str, Any]]:
    """Récupère les extraits d'un lot de pages, en suivant la pagination.

    Quand l'API répartit les extraits sur plusieurs réponses, chaque réponse
    répète les pages : leurs champs sont fusionnés par identifiant de page.
    """
    params = query_params(
        prop="extracts|info",
        pageids="|".join(str(page_id) for page_id in page_ids),
        explaintext="1",
        exsectionformat="wiki",
        exlimit="max",
    )
    merged: dict[int, dict[str, Any]] = {}
    for response in paginate(api, params):
        for page in pages_of(response):
            merged.setdefault(page["pageid"], {}).update(page)
    return merged
