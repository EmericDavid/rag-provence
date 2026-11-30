"""Textes du Corpus fournis avec le dépôt (`data/`), comparés au Manifeste."""

from pathlib import Path

from rag_provence.corpus.manifest import load_manifest
from rag_provence.corpus.storage import load_articles
from rag_provence.ingestion import select_by_manifest

ROOT = Path(__file__).resolve().parents[1]
# Seul article du Manifeste sans texte : sa Révision avait changé avant le
# téléchargement.
WITHOUT_TEXT = ("Terre cuite provençale",)


def test_les_textes_fournis_sont_les_revisions_du_manifeste() -> None:
    manifest = load_manifest(ROOT / "corpus" / "manifeste.json")

    selection = select_by_manifest(manifest, load_articles(ROOT / "data"))

    assert tuple(selection.not_downloaded) == WITHOUT_TEXT
    assert tuple(selection.other_revision) == ()
    assert selection.outside_manifest == 0
