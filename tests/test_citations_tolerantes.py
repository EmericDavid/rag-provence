"""Seam 1 : l'assemblage des Sources citées tolère les formes de marqueurs
que le modèle produit parfois : « [1, 2] » et « [1][2] »."""

from test_ask_api import QUESTION_FONDATION, make_harness


def test_deux_marqueurs_colles_citent_les_deux_sources() -> None:
    harness = make_harness(reply="Fondé en 1187 [1][2].")

    body = harness.ask(QUESTION_FONDATION)

    assert [s["number"] for s in body["sources"]] == [1, 2]


def test_un_marqueur_a_plusieurs_numeros_cite_chaque_source() -> None:
    harness = make_harness(reply="Fondé en 1187 [1, 2].")

    body = harness.ask(QUESTION_FONDATION)

    assert [s["number"] for s in body["sources"]] == [1, 2]
    assert body["answer"] == "Fondé en 1187 [1] [2]."


def test_les_numeros_sans_espace_ni_point_virgule_sont_aussi_lus() -> None:
    harness = make_harness(reply="A [1,3] puis B [2 ; 3].")

    body = harness.ask(QUESTION_FONDATION)

    assert [s["number"] for s in body["sources"]] == [1, 2, 3]


def test_dans_un_marqueur_groupe_seuls_les_numeros_valides_sont_conserves() -> None:
    harness = make_harness(
        reply="Vrai [1, 250], tout faux [0, 251].",
        retrieval_candidates=5,
        reranking_keep=3,
    )

    body = harness.ask(QUESTION_FONDATION)

    assert [s["number"] for s in body["sources"]] == [1]
    assert body["answer"] == "Vrai [1], tout faux."
