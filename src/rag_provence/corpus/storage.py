"""Stockage local des textes téléchargés, sous forme d'objets `Article`.

Un fichier JSON par article, dans le sous-dossier `articles` du dossier de
données (`data/`, ignoré par git : le texte des articles n'est jamais versionné).
"""

import json
from pathlib import Path
from typing import Any

from ..articles import Article

ARTICLES_SUBDIRECTORY = "articles"


def _path_of(data_dir: Path, page_id: int) -> Path:
    return data_dir / ARTICLES_SUBDIRECTORY / f"{page_id}.json"


def save_article(data_dir: Path, article: Article) -> None:
    path = _path_of(data_dir, article.page_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "titre": article.title,
        "page_id": article.page_id,
        "revision_id": article.revision_id,
        "texte": article.text,
    }
    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    path.write_bytes(text.encode("utf-8"))


def stored_revision(data_dir: Path, page_id: int) -> int | None:
    """Identifiant de la Révision stockée pour cette page, ou None."""
    path = _path_of(data_dir, page_id)
    if not path.exists():
        return None
    try:
        return _read(path).revision_id
    except ValueError:
        # Fichier abîmé (écriture interrompue, par exemple) : à retélécharger.
        return None


def load_articles(data_dir: Path) -> list[Article]:
    """Tous les articles stockés, triés par identifiant de page."""
    directory = data_dir / ARTICLES_SUBDIRECTORY
    if not directory.is_dir():
        return []
    articles = [_read(path) for path in directory.glob("*.json")]
    return sorted(articles, key=lambda a: a.page_id)


def _read(path: Path) -> Article:
    try:
        document: Any = json.loads(path.read_text(encoding="utf-8"))
        return Article(
            title=str(document["titre"]),
            page_id=int(document["page_id"]),
            revision_id=int(document["revision_id"]),
            text=str(document["texte"]),
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Article stocké illisible ({path}) : {error!r}") from None
