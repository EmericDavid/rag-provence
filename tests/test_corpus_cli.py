"""Commande de constitution du Corpus et adaptateur HTTP, sans accès réseau."""

import socket
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fake_mediawiki import FakeCategory, FakeMediaWiki, FakePage

from rag_provence.config import load_settings
from rag_provence.corpus import MediaWikiError, load_articles, load_manifest
from rag_provence.corpus.__main__ import main
from rag_provence.corpus.http import ContactMissingError, HttpMediaWikiApi

ROOT = "Catégorie:Provence-Alpes-Côte d'Azur"
# Valeur de test sans rapport avec une vraie personne.
TEST_CONTACT = "https://exemple.invalid/contact-test"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("les tests de constitution du Corpus n'ont pas de réseau")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    yield


def sample_wiki() -> FakeMediaWiki:
    pages = [
        FakePage("Avignon", 2, 102, text="Avignon est une ville.\n\n== Histoire ==\nPapes.\n" * 20),
        FakePage("Nice", 5, 105, text="Nice est une ville.\n\n== Climat ==\nDoux.\n" * 20),
        FakePage("Hameau", 4, 104, text="Court."),
        FakePage("Hollywood", 6, 106, text="Hollywood est un quartier.\n" * 30),
    ]
    categories = {
        ROOT: FakeCategory(
            ["Catégorie:Vaucluse", "Catégorie:Alpes-Maritimes"], []
        ),
        "Catégorie:Vaucluse": FakeCategory([], [2, 4]),
        "Catégorie:Alpes-Maritimes": FakeCategory(["Catégorie:Cinéma américain"], [5]),
        "Catégorie:Cinéma américain": FakeCategory([], [6]),
    }
    return FakeMediaWiki(pages, categories)


# --- Commande -----------------------------------------------------------------


def test_construire_ecrit_le_manifeste_et_affiche_le_bilan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "corpus" / "manifeste.json"

    code = main(
        ["construire", "--manifeste", str(manifest_path), "--seuil", "100"],
        environ={},
        api=sample_wiki(),
    )
    output = capsys.readouterr().out

    assert code == 0
    assert sorted(e.title for e in load_manifest(manifest_path).entries) == [
        "Avignon",
        "Hollywood",
        "Nice",
    ]
    assert "Articles retenus : 3" in output
    assert "Ébauches retirées : 1" in output
    assert "Distribution des longueurs" in output
    assert "Catégories qui semblent hors sujet" in output
    assert "Catégorie:Cinéma américain" in output


def test_construire_applique_la_profondeur_et_le_plafond_donnes_en_options(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifeste.json"

    main(
        ["construire", "--manifeste", str(manifest_path), "--profondeur", "1", "--plafond", "1"],
        environ={},
        api=sample_wiki(),
    )

    manifest = load_manifest(manifest_path)
    assert (manifest.max_depth, manifest.max_articles) == (1, 1)
    assert len(manifest.entries) == 1


def test_telecharger_ecrit_les_textes_sans_toucher_au_manifeste(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "manifeste.json"
    wiki = sample_wiki()
    main(["construire", "--manifeste", str(manifest_path)], environ={}, api=wiki)
    before = manifest_path.read_bytes()
    capsys.readouterr()

    code = main(
        ["telecharger", "--manifeste", str(manifest_path), "--donnees", str(tmp_path / "data")],
        environ={},
        api=wiki,
    )
    output = capsys.readouterr().out

    assert code == 0
    assert manifest_path.read_bytes() == before
    assert {a.title for a in load_articles(tmp_path / "data")} == {
        "Avignon",
        "Nice",
        "Hameau",
        "Hollywood",
    }
    assert "Textes écrits : 4" in output


def test_sans_contact_la_commande_reelle_echoue_avec_un_message_clair(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "manifeste.json"

    code = main(["construire", "--manifeste", str(manifest_path)], environ={})
    error = capsys.readouterr().err

    assert code != 0
    assert "RAG_WIKIMEDIA_CONTACT" in error
    assert not manifest_path.exists()


def test_une_erreur_de_l_api_est_rapportee_sans_trace_d_appel(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Broken:
        def get(self, params: object) -> dict[str, object]:
            raise MediaWikiError("maxlag : serveur occupé")

    code = main(
        ["construire", "--manifeste", str(tmp_path / "m.json")],
        environ={},
        api=Broken(),
    )

    assert code != 0
    assert "serveur occupé" in capsys.readouterr().err


# --- Réglage ------------------------------------------------------------------


def test_le_contact_est_un_reglage_vide_par_defaut() -> None:
    assert load_settings({}).wikimedia_contact == ""


def test_le_contact_se_lit_dans_la_variable_d_environnement() -> None:
    settings = load_settings({"RAG_WIKIMEDIA_CONTACT": TEST_CONTACT})

    assert settings.wikimedia_contact == TEST_CONTACT


# --- Adaptateur HTTP (transport simulé) --------------------------------------------


def make_api(
    handler: httpx.MockTransport, sleeps: list[float] | None = None
) -> HttpMediaWikiApi:
    recorded = sleeps if sleeps is not None else []
    return HttpMediaWikiApi(
        TEST_CONTACT,
        transport=handler,
        sleep=recorded.append,
        pause_seconds=0,
    )


def test_le_user_agent_est_descriptif_et_porte_le_contact() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"query": {"pages": []}})

    make_api(httpx.MockTransport(handler)).get({"action": "query"})

    user_agent = seen[0].headers["User-Agent"]
    assert "rag-provence" in user_agent
    assert TEST_CONTACT in user_agent
    assert seen[0].method == "GET"
    assert seen[0].url.host == "fr.wikipedia.org"
    assert seen[0].url.params["action"] == "query"


def test_l_adaptateur_refuse_un_contact_vide() -> None:
    with pytest.raises(ContactMissingError, match="RAG_WIKIMEDIA_CONTACT"):
        HttpMediaWikiApi("   ")


def test_l_adaptateur_attend_puis_reessaie_quand_l_api_demande_de_ralentir() -> None:
    answers = iter(
        [
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, json={"query": {}}),
        ]
    )
    sleeps: list[float] = []

    api = make_api(httpx.MockTransport(lambda request: next(answers)), sleeps)

    assert api.get({"action": "query"}) == {"query": {}}
    assert sleeps == [7]


def test_l_adaptateur_leve_une_erreur_claire_sur_une_erreur_de_l_api() -> None:
    body = {"error": {"code": "badvalue", "info": "Valeur invalide"}}
    api = make_api(httpx.MockTransport(lambda request: httpx.Response(200, json=body)))

    with pytest.raises(MediaWikiError, match="badvalue"):
        api.get({"action": "query"})


def test_une_pause_separe_les_requetes_successives() -> None:
    sleeps: list[float] = []
    api = HttpMediaWikiApi(
        TEST_CONTACT,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"query": {}})
        ),
        sleep=sleeps.append,
        pause_seconds=0.5,
    )

    for _ in range(3):
        api.get({"action": "query"})

    # Pas de pause avant la première requête, une avant chacune des suivantes.
    assert sleeps == [0.5, 0.5]
