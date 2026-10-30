"""Construction du Manifeste avec une API MediaWiki simulée (aucun accès réseau)."""

import socket
from collections.abc import Iterator
from pathlib import Path

import pytest
from fake_mediawiki import FakeCategory, FakeMediaWiki, FakePage

from rag_provence.corpus import (
    ManifestEntry,
    build_manifest,
    load_manifest,
    write_manifest,
)

ROOT = "Catégorie:Provence-Alpes-Côte d'Azur"
VAUCLUSE = "Catégorie:Vaucluse"
ALPES_MARITIMES = "Catégorie:Alpes-Maritimes"
HISTOIRE_AVIGNON = "Catégorie:Histoire d'Avignon"
REMPARTS = "Catégorie:Remparts"
CINEMA = "Catégorie:Cinéma américain"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("les tests de constitution du Corpus n'ont pas de réseau")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    yield


def article(title: str, page_id: int, revision_id: int, size: int = 5000) -> FakePage:
    return FakePage(title, page_id, revision_id, text="x" * size)


def sample_pages() -> list[FakePage]:
    return [
        article("Provence", 1, 101),
        article("Avignon", 2, 102),
        article("Pont Saint-Bénézet", 3, 103, size=800),
        article("Ébauche de hameau", 4, 104, size=90),
        article("Nice", 5, 105),
        article("Hollywood", 6, 106),
        article("Palais des papes", 7, 107),
        FakePage("Avignon (redirection)", 8, 108, redirect=True, length=40),
        FakePage("Modèle:Infobox Commune", 9, 109, namespace=10, length=3000),
        article("Remparts d'Avignon", 10, 110),
    ]


def sample_categories() -> dict[str, FakeCategory]:
    return {
        ROOT: FakeCategory([VAUCLUSE, ALPES_MARITIMES], [1, 9]),
        VAUCLUSE: FakeCategory([HISTOIRE_AVIGNON], [2, 3, 4, 8]),
        ALPES_MARITIMES: FakeCategory([CINEMA], [5]),
        HISTOIRE_AVIGNON: FakeCategory([VAUCLUSE, REMPARTS], [7, 2]),
        REMPARTS: FakeCategory([], [10]),
        CINEMA: FakeCategory([], [6]),
    }


def sample_wiki(
    *, members_per_response: int = 2, reverse_listing: bool = False
) -> FakeMediaWiki:
    return FakeMediaWiki(
        sample_pages(),
        sample_categories(),
        members_per_response=members_per_response,
        reverse_listing=reverse_listing,
    )


def titles(entries: tuple[ManifestEntry, ...]) -> list[str]:
    return sorted(entry.title for entry in entries)


def test_le_manifeste_liste_titre_page_et_revision_de_chaque_article() -> None:
    report = build_manifest(sample_wiki(), root=ROOT, max_depth=3, max_articles=100)

    avignon = next(e for e in report.manifest.entries if e.title == "Avignon")
    assert (avignon.page_id, avignon.revision_id) == (2, 102)


def test_le_parcours_est_recursif_sans_doublon_ni_boucle_ni_page_hors_article() -> None:
    report = build_manifest(sample_wiki(), root=ROOT, max_depth=3, max_articles=100)

    # Avignon est dans deux catégories, Vaucluse et Histoire d'Avignon forment une
    # boucle, une redirection et une page de l'espace Modèle ne sont pas des
    # articles.
    assert titles(report.manifest.entries) == [
        "Avignon",
        "Hollywood",
        "Nice",
        "Palais des papes",
        "Pont Saint-Bénézet",
        "Provence",
        "Remparts d'Avignon",
        "Ébauche de hameau",
    ]


def test_la_profondeur_limite_le_parcours_des_categories() -> None:
    report = build_manifest(sample_wiki(), root=ROOT, max_depth=1, max_articles=100)

    # Profondeur 1 : la racine et ses sous-catégories directes seulement.
    assert titles(report.manifest.entries) == [
        "Avignon",
        "Nice",
        "Pont Saint-Bénézet",
        "Provence",
        "Ébauche de hameau",
    ]


def test_les_ebauches_sous_le_seuil_de_longueur_sont_retirees() -> None:
    report = build_manifest(
        sample_wiki(), root=ROOT, max_depth=3, max_articles=100, min_length=500
    )

    assert "Ébauche de hameau" not in titles(report.manifest.entries)
    assert "Pont Saint-Bénézet" in titles(report.manifest.entries)
    assert report.removed_as_stubs == 1


def test_le_seuil_est_inclusif_pour_un_article_de_la_longueur_exacte() -> None:
    report = build_manifest(
        sample_wiki(), root=ROOT, max_depth=3, max_articles=100, min_length=800
    )

    assert "Pont Saint-Bénézet" in titles(report.manifest.entries)


def test_le_plafond_limite_le_nombre_d_articles_retenus() -> None:
    report = build_manifest(sample_wiki(), root=ROOT, max_depth=3, max_articles=3)

    # Le tirage est déterministe, mais il ne dépend ni de la profondeur ni du
    # titre : seul le nombre retenu est vérifié ici (voir test_corpus_sampling).
    assert len(report.manifest.entries) == 3
    assert report.cap_reached is True
    assert report.candidates_count == 8


def test_les_ebauches_ne_comptent_pas_dans_le_plafond() -> None:
    report = build_manifest(
        sample_wiki(), root=ROOT, max_depth=3, max_articles=5, min_length=500
    )

    assert len(report.manifest.entries) == 5
    assert "Ébauche de hameau" not in titles(report.manifest.entries)


def test_la_pagination_de_l_api_ne_fait_perdre_aucun_article() -> None:
    small_pages = build_manifest(
        sample_wiki(members_per_response=1), root=ROOT, max_depth=3, max_articles=100
    )
    one_page = build_manifest(
        sample_wiki(members_per_response=500), root=ROOT, max_depth=3, max_articles=100
    )

    assert small_pages.manifest.entries == one_page.manifest.entries


def test_la_racine_peut_etre_donnee_sans_le_prefixe_de_categorie() -> None:
    report = build_manifest(
        sample_wiki(), root="Provence-Alpes-Côte d'Azur", max_depth=0, max_articles=100
    )

    assert titles(report.manifest.entries) == ["Provence"]


def test_deux_constructions_sur_les_memes_donnees_donnent_le_meme_fichier(
    tmp_path: Path,
) -> None:
    first = build_manifest(sample_wiki(), root=ROOT, max_depth=3, max_articles=100)
    # L'ordre des réponses de l'API ne doit pas changer le fichier.
    second = build_manifest(
        sample_wiki(reverse_listing=True, members_per_response=3),
        root=ROOT,
        max_depth=3,
        max_articles=100,
    )

    write_manifest(first.manifest, tmp_path / "a.json")
    write_manifest(second.manifest, tmp_path / "b.json")

    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_le_manifeste_ecrit_se_relit_a_l_identique(tmp_path: Path) -> None:
    report = build_manifest(sample_wiki(), root=ROOT, max_depth=3, max_articles=100)
    path = tmp_path / "corpus" / "manifeste.json"

    write_manifest(report.manifest, path)

    assert load_manifest(path) == report.manifest


def test_le_manifeste_ecrit_est_trie_et_lisible() -> None:
    report = build_manifest(sample_wiki(), root=ROOT, max_depth=3, max_articles=100)
    page_ids = [entry.page_id for entry in report.manifest.entries]

    assert page_ids == sorted(page_ids)


def test_un_manifeste_illisible_est_refuse_avec_un_message_clair(
    tmp_path: Path,
) -> None:
    path = tmp_path / "manifeste.json"
    path.write_text('{"articles": [{"titre": "Avignon"}]}', encoding="utf-8")

    with pytest.raises(ValueError, match="Manifeste"):
        load_manifest(path)


def test_le_rapport_donne_la_distribution_des_longueurs_des_articles_examines() -> None:
    report = build_manifest(sample_wiki(), root=ROOT, max_depth=3, max_articles=100)
    distribution = report.distribution

    # Longueurs examinées : 90, 800 et six articles de 5000 octets (la redirection
    # et la page de l'espace Modèle ne sont pas des articles).
    assert distribution.count == 8
    assert (distribution.minimum, distribution.maximum) == (90, 5000)
    assert distribution.percentiles == {10: 90, 25: 800, 50: 5000, 75: 5000, 90: 5000}


def test_la_distribution_couvre_aussi_les_ebauches_retirees() -> None:
    report = build_manifest(
        sample_wiki(), root=ROOT, max_depth=3, max_articles=100, min_length=500
    )

    assert report.distribution.count == 8
    assert len(report.manifest.entries) == 7


def test_le_rapport_compte_les_articles_retenus_et_les_redirections_ignorees() -> None:
    report = build_manifest(sample_wiki(), root=ROOT, max_depth=3, max_articles=100)

    assert len(report.manifest.entries) == 8
    assert report.redirects_skipped == 1


def test_une_page_supprimee_entre_le_parcours_et_la_lecture_est_ignoree() -> None:
    pages = sample_pages()
    pages[1].missing = True  # Avignon a disparu
    wiki = FakeMediaWiki(pages, sample_categories())

    report = build_manifest(wiki, root=ROOT, max_depth=3, max_articles=100)

    assert "Avignon" not in titles(report.manifest.entries)
    assert report.missing_skipped == 1


def test_le_rapport_signale_les_categories_derivees_qui_semblent_hors_sujet() -> None:
    report = build_manifest(sample_wiki(), root=ROOT, max_depth=3, max_articles=100)
    suspects = {s.name: s for s in report.suspect_categories}

    # « Cinéma américain » ne partage aucun terme avec la racine ni avec ses
    # sous-catégories directes ; « Vaucluse » est une sous-catégorie directe.
    assert CINEMA in suspects
    assert suspects[CINEMA].depth == 2
    assert suspects[CINEMA].article_count == 1
    assert VAUCLUSE not in suspects
    assert ROOT not in suspects


def test_les_termes_attendus_peuvent_etre_imposes() -> None:
    report = build_manifest(
        sample_wiki(),
        root=ROOT,
        max_depth=3,
        max_articles=100,
        expected_terms=["avignon", "cinema"],
    )
    names = {s.name for s in report.suspect_categories}

    assert CINEMA not in names
    assert HISTOIRE_AVIGNON not in names
    assert REMPARTS in names
