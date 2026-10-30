"""Seam 1 : la page web est servie par l'application.

Les tests vérifient ce que le visiteur reçoit : une page HTML qui annonce le
périmètre du Corpus et la licence, propose des exemples de questions et ne
contient aucun tiret cadratin. Le comportement du JavaScript est vérifié à la
main dans un navigateur.
"""

from test_ask_api import make_harness


def get_page() -> tuple[int, str, str]:
    response = make_harness().client.get("/")
    return response.status_code, response.headers["content-type"], response.text


def test_la_page_est_servie_en_html() -> None:
    status, content_type, text = get_page()

    assert status == 200
    assert content_type.startswith("text/html")
    assert text.lstrip().lower().startswith("<!doctype html>")
    assert '<html lang="fr"' in text


def test_la_page_mentionne_la_licence_cc_by_sa_avec_un_lien() -> None:
    _, _, text = get_page()

    assert "CC BY-SA" in text
    assert "https://creativecommons.org/licenses/by-sa/4.0/deed.fr" in text


def test_la_page_annonce_le_perimetre_du_corpus() -> None:
    _, _, text = get_page()

    assert "Provence-Alpes-Côte d'Azur" in text or "Provence-Alpes-Côte d’Azur" in text


def test_la_page_propose_des_exemples_de_questions_cliquables() -> None:
    _, _, text = get_page()

    assert "Avignon" in text
    assert "Palais des papes" in text
    assert "Luberon" in text
    assert 'class="example"' in text


def test_la_page_interroge_la_route_de_flux() -> None:
    _, _, text = get_page()

    assert "/ask/stream" in text


def test_la_page_est_adaptee_aux_petits_ecrans_et_aux_deux_modes() -> None:
    _, _, text = get_page()

    assert 'name="viewport"' in text
    assert "prefers-color-scheme: dark" in text


def test_la_page_ne_contient_aucun_tiret_cadratin_ni_demi_cadratin() -> None:
    _, _, text = get_page()

    assert chr(0x2014) not in text
    assert chr(0x2013) not in text
