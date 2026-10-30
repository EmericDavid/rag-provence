"""Téléchargement des textes à partir d'un Manifeste, avec une API simulée."""

import socket
from collections.abc import Iterator
from pathlib import Path

import pytest
from fake_mediawiki import FakeMediaWiki, FakePage

from rag_provence.articles import Article
from rag_provence.corpus import (
    Manifest,
    ManifestEntry,
    download_texts,
    load_articles,
    load_manifest,
    write_manifest,
)

AVIGNON_TEXT = (
    "Avignon est une commune du Vaucluse.\n\n"
    "== Histoire ==\nLa ville accueille la papauté au XIVe siècle.\n\n"
    "=== Remparts ===\nLes remparts entourent le centre historique.\n"
)
NICE_TEXT = "Nice est une commune des Alpes-Maritimes.\n\n== Géographie ==\nSur la côte.\n"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("les tests de constitution du Corpus n'ont pas de réseau")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    yield


def manifest_of(*entries: ManifestEntry) -> Manifest:
    return Manifest(
        root="Catégorie:Provence-Alpes-Côte d'Azur",
        max_depth=2,
        max_articles=3000,
        min_length=0,
        entries=entries,
    )


def wiki_with(*pages: FakePage, extracts_per_response: int = 2) -> FakeMediaWiki:
    return FakeMediaWiki(
        list(pages), {}, extracts_per_response=extracts_per_response
    )


def avignon() -> FakePage:
    return FakePage("Avignon", 2, 102, text=AVIGNON_TEXT)


def nice() -> FakePage:
    return FakePage("Nice", 5, 105, text=NICE_TEXT)


AVIGNON_ENTRY = ManifestEntry("Avignon", 2, 102)
NICE_ENTRY = ManifestEntry("Nice", 5, 105)


def extract_requests(wiki: FakeMediaWiki) -> list[dict[str, str]]:
    return [r for r in wiki.requests if "extracts" in r.get("prop", "")]


def test_les_textes_sont_ecrits_comme_articles_avec_les_titres_de_sections(
    tmp_path: Path,
) -> None:
    wiki = wiki_with(avignon(), nice())

    report = download_texts(wiki, manifest_of(AVIGNON_ENTRY, NICE_ENTRY), tmp_path)

    assert report.saved == 2
    assert load_articles(tmp_path) == [
        Article("Avignon", 2, 102, AVIGNON_TEXT),
        Article("Nice", 5, 105, NICE_TEXT),
    ]
    assert "== Histoire ==" in load_articles(tmp_path)[0].text


def test_le_texte_brut_est_demande_avec_les_titres_de_sections_en_wiki(
    tmp_path: Path,
) -> None:
    wiki = wiki_with(avignon())

    download_texts(wiki, manifest_of(AVIGNON_ENTRY), tmp_path)

    request = extract_requests(wiki)[0]
    assert request["explaintext"] == "1"
    assert request["exsectionformat"] == "wiki"
    assert request["pageids"] == "2"


def test_la_pagination_des_extraits_ne_perd_aucun_texte(tmp_path: Path) -> None:
    pages = [FakePage(f"Article {n}", n, 1000 + n, text=f"Texte {n}.") for n in range(1, 8)]
    wiki = wiki_with(*pages, extracts_per_response=2)
    manifest = manifest_of(*(ManifestEntry(p.title, p.page_id, p.revision_id) for p in pages))

    report = download_texts(wiki, manifest, tmp_path)

    assert report.saved == 7
    assert [a.text for a in load_articles(tmp_path)] == [f"Texte {n}." for n in range(1, 8)]


def test_les_pages_sont_demandees_par_lots_dans_la_limite_de_l_api(
    tmp_path: Path,
) -> None:
    pages = [FakePage(f"Article {n}", n, 1000 + n, text=f"Texte {n}.") for n in range(1, 46)]
    wiki = wiki_with(*pages, extracts_per_response=1000)
    manifest = manifest_of(*(ManifestEntry(p.title, p.page_id, p.revision_id) for p in pages))

    download_texts(wiki, manifest, tmp_path)

    sizes = [len(r["pageids"].split("|")) for r in extract_requests(wiki)]
    assert sum(sizes) == 45
    assert max(sizes) <= 20  # limite des extraits en texte brut sur toute la page
    assert len(load_articles(tmp_path)) == 45


def test_telecharger_ne_modifie_pas_le_manifeste(tmp_path: Path) -> None:
    path = tmp_path / "corpus" / "manifeste.json"
    write_manifest(manifest_of(AVIGNON_ENTRY, NICE_ENTRY), path)
    before = path.read_bytes()

    download_texts(wiki_with(avignon(), nice()), load_manifest(path), tmp_path / "data")

    assert path.read_bytes() == before


def test_une_revision_deja_presente_n_est_pas_retelechargee(tmp_path: Path) -> None:
    manifest = manifest_of(AVIGNON_ENTRY, NICE_ENTRY)
    download_texts(wiki_with(avignon(), nice()), manifest, tmp_path)

    second_wiki = wiki_with(avignon(), nice())
    report = download_texts(second_wiki, manifest, tmp_path)

    assert extract_requests(second_wiki) == []
    assert (report.saved, report.already_present) == (0, 2)
    assert len(load_articles(tmp_path)) == 2


def test_une_revision_modifiee_depuis_le_manifeste_n_est_pas_ecrite(
    tmp_path: Path,
) -> None:
    newer = FakePage("Avignon", 2, 999, text="Texte d'une révision plus récente.")
    manifest = manifest_of(AVIGNON_ENTRY, NICE_ENTRY)

    report = download_texts(wiki_with(newer, nice()), manifest, tmp_path)

    # Les extraits ne donnent que la dernière révision : le texte ne serait pas
    # celui que le Manifeste désigne.
    assert [a.title for a in load_articles(tmp_path)] == ["Nice"]
    assert report.revision_changed == ("Avignon",)


def test_une_page_absente_ou_redirigee_ne_fait_pas_echouer_le_telechargement(
    tmp_path: Path,
) -> None:
    gone = FakePage("Supprimé", 7, 107, missing=True)
    moved = FakePage("Ancien titre", 8, 108, redirect=True, text="")
    manifest = manifest_of(
        AVIGNON_ENTRY, ManifestEntry("Supprimé", 7, 107), ManifestEntry("Ancien titre", 8, 108)
    )

    report = download_texts(wiki_with(avignon(), gone, moved), manifest, tmp_path)

    assert [a.title for a in load_articles(tmp_path)] == ["Avignon"]
    assert report.missing == ("Supprimé",)
    assert report.redirected == ("Ancien titre",)


def test_un_article_sans_extrait_est_signale_sans_etre_ecrit(tmp_path: Path) -> None:
    empty = FakePage("Page vide", 9, 109, text="")
    manifest = manifest_of(ManifestEntry("Page vide", 9, 109), AVIGNON_ENTRY)

    report = download_texts(wiki_with(empty, avignon()), manifest, tmp_path)

    assert [a.title for a in load_articles(tmp_path)] == ["Avignon"]
    assert report.without_text == ("Page vide",)


def test_load_articles_sur_un_dossier_inexistant_renvoie_une_liste_vide(
    tmp_path: Path,
) -> None:
    assert load_articles(tmp_path / "absent") == []
