"""Manifeste : liste figée des articles du Corpus, versionnée dans le dépôt.

Le fichier est un JSON stable : articles triés par identifiant de page, clés
triées, indentation fixe, fins de ligne LF. Deux constructions sur les mêmes
données donnent le même fichier octet pour octet.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT_VERSION = 1


@dataclass(frozen=True)
class ManifestEntry:
    """Un article du Corpus, identifié par sa Révision."""

    title: str
    page_id: int
    revision_id: int


@dataclass(frozen=True)
class Manifest:
    """Les articles retenus et les paramètres qui ont servi à les choisir."""

    root: str
    max_depth: int
    max_articles: int
    min_length: int
    entries: tuple[ManifestEntry, ...]
    # Graine du tirage qui applique le plafond, et préfixes de titres exclus des
    # candidats : avec la racine, la profondeur, le seuil et le plafond, ce sont
    # les paramètres qui permettent de refaire la même sélection.
    seed: str = ""
    excluded_prefixes: tuple[str, ...] = ()


def write_manifest(manifest: Manifest, path: Path) -> None:
    document = {
        "version": FORMAT_VERSION,
        "racine": manifest.root,
        "profondeur": manifest.max_depth,
        "plafond": manifest.max_articles,
        "seuil_longueur_octets": manifest.min_length,
        "graine": manifest.seed,
        "prefixes_exclus": list(manifest.excluded_prefixes),
        "articles": [
            {
                "titre": entry.title,
                "page_id": entry.page_id,
                "revision_id": entry.revision_id,
            }
            for entry in sorted(manifest.entries, key=lambda e: e.page_id)
        ],
    }
    text = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def load_manifest(path: Path) -> Manifest:
    try:
        document: Any = json.loads(path.read_text(encoding="utf-8"))
        if document["version"] != FORMAT_VERSION:
            raise ValueError(f"version {document['version']} non prise en charge")
        entries = tuple(
            ManifestEntry(
                title=str(raw["titre"]),
                page_id=int(raw["page_id"]),
                revision_id=int(raw["revision_id"]),
            )
            for raw in document["articles"]
        )
        return Manifest(
            root=str(document["racine"]),
            max_depth=int(document["profondeur"]),
            max_articles=int(document["plafond"]),
            min_length=int(document["seuil_longueur_octets"]),
            entries=entries,
            seed=str(document["graine"]),
            excluded_prefixes=tuple(str(p) for p in document["prefixes_exclus"]),
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Manifeste illisible ({path}) : {error!r}") from None
