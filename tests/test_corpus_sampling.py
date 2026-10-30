"""Plafond du Corpus : tirage déterministe sur l'ensemble des candidats.

Le plafond ne doit pas dépendre de l'ordre du parcours (ni de l'ordre
alphabétique des catégories) : les fixtures ont plus de candidats que le plafond,
répartis dans des catégories de A à Z.
"""

import string
from pathlib import Path

import pytest
from fake_mediawiki import FakeCategory, FakeMediaWiki, FakePage

from rag_provence.corpus import (
    RequestLimitError,
    build_manifest,
    load_manifest,
    write_manifest,
)
from rag_provence.corpus.__main__ import main

ROOT = "Catégorie:Provence-Alpes-Côte d'Azur"
PAGES_PER_CATEGORY = 10
LISTS_PER_CATEGORY = 2


def alphabet_wiki(*, members_per_response: int = 4, reverse_listing: bool = False) -> FakeMediaWiki:
    """26 catégories (A à Z) de 10 articles chacune, dont 2 titres « Liste ... »."""
    pages: list[FakePage] = []
    categories: dict[str, FakeCategory] = {}
    next_id = 1000
    for letter in string.ascii_uppercase:
        ids: list[int] = []
        for index in range(PAGES_PER_CATEGORY):
            if index < LISTS_PER_CATEGORY:
                title = f"Liste des {letter} numéro {index}"
            else:
                title = f"{letter} article {index}"
            pages.append(FakePage(title, next_id, next_id + 500000, text="x" * 2000))
            ids.append(next_id)
            next_id += 1
        categories[f"Catégorie:Thème {letter}"] = FakeCategory([], ids)
    categories[ROOT] = FakeCategory(list(c for c in categories), [])
    return FakeMediaWiki(
        pages,
        categories,
        members_per_response=members_per_response,
        reverse_listing=reverse_listing,
    )


def titles_of(manifest_entries: tuple[object, ...]) -> list[str]:
    return sorted(getattr(entry, "title") for entry in manifest_entries)


def test_le_plafond_tire_aussi_dans_les_categories_de_la_fin_de_l_alphabet() -> None:
    report = build_manifest(alphabet_wiki(), root=ROOT, max_depth=1, max_articles=30)

    titles = titles_of(report.manifest.entries)
    letters = {title[0] for title in titles if not title.startswith("Liste")}
    late = [t for t in titles if t[0] >= "N" and not t.startswith("Liste")]
    assert len(titles) == 30
    assert report.cap_reached is True
    assert report.candidates_count == 26 * PAGES_PER_CATEGORY
    # Un préfixe alphabétique de 30 articles ne couvrirait que les premières lettres.
    assert len(letters) >= 10
    assert len(late) >= 5


def test_le_tirage_est_identique_a_chaque_execution_quel_que_soit_l_ordre_de_l_api(
    tmp_path: Path,
) -> None:
    first = build_manifest(alphabet_wiki(), root=ROOT, max_depth=1, max_articles=30)
    second = build_manifest(
        alphabet_wiki(reverse_listing=True, members_per_response=7),
        root=ROOT,
        max_depth=1,
        max_articles=30,
    )

    write_manifest(first.manifest, tmp_path / "a.json")
    write_manifest(second.manifest, tmp_path / "b.json")

    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_le_tirage_change_quand_la_graine_change() -> None:
    one = build_manifest(
        alphabet_wiki(), root=ROOT, max_depth=1, max_articles=30, seed="graine-un"
    )
    two = build_manifest(
        alphabet_wiki(), root=ROOT, max_depth=1, max_articles=30, seed="graine-deux"
    )

    assert one.manifest.entries != two.manifest.entries
    assert one.manifest.seed == "graine-un"
    assert two.manifest.seed == "graine-deux"


def test_sous_le_plafond_tous_les_candidats_sont_retenus() -> None:
    report = build_manifest(alphabet_wiki(), root=ROOT, max_depth=1, max_articles=1000)

    assert len(report.manifest.entries) == 26 * PAGES_PER_CATEGORY
    assert report.cap_reached is False


def test_les_ebauches_sont_retirees_avant_le_tirage() -> None:
    wiki = alphabet_wiki()
    stub_ids = [1000 + index for index in range(0, 260, 2)]
    for page_id in stub_ids:
        wiki.pages[page_id].length = 10

    report = build_manifest(
        wiki, root=ROOT, max_depth=1, max_articles=50, min_length=500
    )

    assert report.removed_as_stubs == 130
    assert report.candidates_count == 130
    assert not {e.page_id for e in report.manifest.entries} & set(stub_ids)
    assert len(report.manifest.entries) == 50


def test_un_prefixe_exclu_retire_les_titres_avant_le_tirage() -> None:
    report = build_manifest(
        alphabet_wiki(),
        root=ROOT,
        max_depth=1,
        max_articles=100,
        excluded_prefixes=["Liste"],
    )

    assert not any(e.title.startswith("Liste") for e in report.manifest.entries)
    assert report.excluded_by_prefix == 26 * LISTS_PER_CATEGORY
    assert report.candidates_count == 26 * (PAGES_PER_CATEGORY - LISTS_PER_CATEGORY)
    assert report.manifest.excluded_prefixes == ("Liste",)


def test_le_manifeste_enregistre_graine_et_exclusions_et_les_relit(
    tmp_path: Path,
) -> None:
    report = build_manifest(
        alphabet_wiki(),
        root=ROOT,
        max_depth=1,
        max_articles=30,
        seed="ma-graine",
        excluded_prefixes=["Liste", "Portail"],
    )
    path = tmp_path / "manifeste.json"

    write_manifest(report.manifest, path)

    loaded = load_manifest(path)
    assert loaded == report.manifest
    assert (loaded.seed, loaded.excluded_prefixes) == ("ma-graine", ("Liste", "Portail"))
    assert loaded.max_articles == 30


def test_le_rapport_donne_la_repartition_par_premier_mot_des_titres_retenus() -> None:
    report = build_manifest(
        alphabet_wiki(), root=ROOT, max_depth=1, max_articles=1000
    )
    counts = dict(report.first_words)

    # 52 titres « Liste des ... », puis 8 titres par lettre : « A article 2 ... ».
    assert report.first_words[0] == ("Liste", 52)
    assert counts["A"] == 8
    assert len(report.first_words) == 10


def test_le_premier_mot_s_arrete_au_trait_d_union_et_a_l_apostrophe() -> None:
    pages = [
        FakePage("Saint-Rémy-de-Provence", 1, 11, text="x" * 900),
        FakePage("Saint Tropez", 2, 12, text="x" * 900),
        FakePage("L'Isle-sur-la-Sorgue", 3, 13, text="x" * 900),
    ]
    wiki = FakeMediaWiki(pages, {ROOT: FakeCategory([], [1, 2, 3])})

    report = build_manifest(wiki, root=ROOT, max_depth=0, max_articles=10)

    assert dict(report.first_words) == {"Saint": 2, "L": 1}


def test_le_nombre_de_requetes_envoyees_est_rapporte() -> None:
    wiki = alphabet_wiki()

    report = build_manifest(wiki, root=ROOT, max_depth=1, max_articles=30)

    assert report.requests_sent == len(wiki.requests)
    assert report.requests_sent > 0


def test_le_parcours_s_arrete_avec_un_message_clair_au_dela_du_maximum_de_requetes() -> None:
    wiki = alphabet_wiki()

    with pytest.raises(RequestLimitError, match="requêtes"):
        build_manifest(
            wiki, root=ROOT, max_depth=1, max_articles=30, max_requests=5
        )

    assert len(wiki.requests) == 5


# --- Commande -----------------------------------------------------------------------


def test_la_commande_accepte_graine_exclusions_repetables_et_affiche_le_bilan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "manifeste.json"
    wiki = alphabet_wiki()

    code = main(
        [
            "construire",
            "--manifeste", str(manifest_path),
            "--profondeur", "1",
            "--plafond", "40",
            "--graine", "essai",
            "--exclure-prefixe", "Liste",
            "--exclure-prefixe", "Portail",
        ],
        environ={},
        api=wiki,
    )
    output = capsys.readouterr().out

    manifest = load_manifest(manifest_path)
    assert code == 0
    assert (manifest.seed, manifest.excluded_prefixes) == ("essai", ("Liste", "Portail"))
    assert len(manifest.entries) == 40
    assert not any(e.title.startswith("Liste") for e in manifest.entries)
    assert "Candidats avant tirage : 208" in output
    assert "Articles retenus : 40" in output
    assert f"Requêtes envoyées : {len(wiki.requests)}" in output
    assert "Répartition par premier mot" in output


def test_la_commande_sans_exclusion_ne_retire_aucun_prefixe(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifeste.json"

    main(
        ["construire", "--manifeste", str(manifest_path), "--profondeur", "1"],
        environ={},
        api=alphabet_wiki(),
    )

    assert load_manifest(manifest_path).excluded_prefixes == ()


def test_la_commande_s_arrete_proprement_quand_le_maximum_de_requetes_est_depasse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "manifeste.json"

    code = main(
        [
            "construire",
            "--manifeste", str(manifest_path),
            "--profondeur", "1",
            "--requetes-max", "5",
        ],
        environ={},
        api=alphabet_wiki(),
    )
    error = capsys.readouterr().err

    assert code != 0
    assert "requêtes" in error
    assert "--requetes-max" in error
    assert not manifest_path.exists()
