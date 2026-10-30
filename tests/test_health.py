"""Route de santé et commande de vérification, avec Ollama et Qdrant simulés.

Les services sont des transports httpx simulés : les tests vérifient l'état
rapporté pour chaque dépendance et les messages d'action en français.
"""

import json
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from articles_fixtures import ALL_ARTICLES
from doubles import LexicalEmbedder, ScriptedGenerator
from fastapi.testclient import TestClient

from rag_provence.api import create_app
from rag_provence.cli import main
from rag_provence.config import Settings
from rag_provence.health import HealthChecker
from rag_provence.pipeline import Rag

LLM = "ministral-3:8b"
EMBEDDING = "qwen3-embedding:0.6b"
SETTINGS = Settings(
    ollama_url="http://ollama.test",
    qdrant_url="http://qdrant.test",
    qdrant_collection="passages",
)


@dataclass
class Services:
    """Ollama et Qdrant simulés : chacun peut être éteint ou incomplet."""

    ollama_up: bool = True
    ollama_models: list[str] = field(default_factory=lambda: [LLM, EMBEDDING])
    qdrant_up: bool = True
    # None : la collection n'existe pas ; sinon ses métadonnées et son effectif.
    collection_metadata: dict[str, Any] | None = field(
        default_factory=lambda: {
            "embedding_model": EMBEDDING,
            "embedding_dimension": 1024,
        }
    )
    points_count: int = 120

    def __call__(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        if host == "ollama.test":
            if not self.ollama_up:
                raise httpx.ConnectError("refused", request=request)
            assert path == "/api/tags"
            return httpx.Response(
                200, json={"models": [{"name": name} for name in self.ollama_models]}
            )
        if not self.qdrant_up:
            raise httpx.ConnectError("refused", request=request)
        if path == "/collections/passages":
            if self.collection_metadata is None:
                return httpx.Response(404, json={"status": {"error": "Not found"}})
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points_count": self.points_count,
                        "config": {"metadata": self.collection_metadata},
                    }
                },
            )
        assert path == "/collections"
        return httpx.Response(200, json={"result": {"collections": []}})

    def checker(self) -> HealthChecker:
        return HealthChecker(SETTINGS, transport=httpx.MockTransport(self))


def make_client(services: Services) -> TestClient:
    rag = Rag(
        embedder=LexicalEmbedder(),
        generator=ScriptedGenerator(),
        settings=SETTINGS,
    )
    rag.ingest(ALL_ARTICLES)
    return TestClient(create_app(rag, health=services.checker()))


def statuses(response: httpx.Response) -> dict[str, dict[str, Any]]:
    body = response.json()
    return {item["name"]: item for item in body["dependencies"]}


def test_tout_est_en_etat_quand_les_services_et_les_modeles_sont_presents() -> None:
    response = make_client(Services()).get("/health")

    assert response.status_code == 200
    assert response.json()["ok"] is True
    by_name = statuses(response)
    assert set(by_name) == {
        "Ollama",
        f"Modèle {LLM}",
        f"Modèle {EMBEDDING}",
        "Qdrant",
        "Collection passages",
    }
    assert all(item["ok"] for item in by_name.values())


def test_un_ollama_eteint_est_signale_et_ses_modeles_ne_sont_pas_verifies() -> None:
    response = make_client(Services(ollama_up=False)).get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["ok"] is False
    by_name = statuses(response)
    assert by_name["Ollama"]["ok"] is False
    assert "démarrez Ollama" in by_name["Ollama"]["message"]
    assert by_name[f"Modèle {LLM}"]["ok"] is False
    assert by_name["Qdrant"]["ok"] is True


def test_un_modele_non_telecharge_est_signale_avec_la_commande_pour_le_telecharger() -> (
    None
):
    response = make_client(Services(ollama_models=[LLM])).get("/health")

    by_name = statuses(response)
    assert by_name[f"Modèle {LLM}"]["ok"] is True
    missing = by_name[f"Modèle {EMBEDDING}"]
    assert missing["ok"] is False
    assert missing["message"].startswith("modèle absent")
    assert f"ollama pull {EMBEDDING}" in missing["message"]


def test_un_modele_sans_etiquette_est_reconnu_sous_son_etiquette_latest() -> None:
    services = Services(ollama_models=["ministral-3:latest", EMBEDDING])
    checker = HealthChecker(
        Settings(
            llm_model="ministral-3",
            ollama_url="http://ollama.test",
            qdrant_url="http://qdrant.test",
        ),
        transport=httpx.MockTransport(services),
    )

    report = checker.check()

    llm = next(d for d in report.dependencies if d.name == "Modèle ministral-3")
    assert llm.ok


def test_un_qdrant_eteint_est_signale_avec_la_commande_docker() -> None:
    response = make_client(Services(qdrant_up=False)).get("/health")

    assert response.status_code == 503
    by_name = statuses(response)
    assert by_name["Qdrant"]["ok"] is False
    assert "docker compose up -d" in by_name["Qdrant"]["message"]
    assert by_name["Ollama"]["ok"] is True


def test_une_collection_absente_demande_d_indexer() -> None:
    response = make_client(Services(collection_metadata=None)).get("/health")

    collection = statuses(response)["Collection passages"]
    assert collection["ok"] is False
    assert "indexer" in collection["message"]


def test_une_collection_indexee_avec_un_autre_modele_demande_une_reindexation() -> None:
    other = {"embedding_model": "qwen3-embedding:4b", "embedding_dimension": 2560}

    response = make_client(Services(collection_metadata=other)).get("/health")

    collection = statuses(response)["Collection passages"]
    assert collection["ok"] is False
    assert "qwen3-embedding:4b" in collection["message"]
    assert "--reindexer" in collection["message"]


def test_l_effectif_de_la_collection_est_indique() -> None:
    response = make_client(Services(points_count=120)).get("/health")

    assert "120" in statuses(response)["Collection passages"]["message"]


def test_la_commande_de_verification_affiche_l_etat_de_chaque_dependance(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["verifier"], settings=SETTINGS, transport=_transport(Services()))

    output = capsys.readouterr().out
    assert code == 0
    assert "Ollama" in output and "Qdrant" in output
    assert f"Modèle {EMBEDDING}" in output


def test_la_commande_de_verification_signale_ce_qui_manque_en_francais(
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = Services(ollama_models=[LLM], qdrant_up=False)

    code = main(["verifier"], settings=SETTINGS, transport=_transport(services))

    output = capsys.readouterr().out
    assert code == 1
    assert f"ollama pull {EMBEDDING}" in output
    assert "docker compose up -d" in output


def _transport(services: Services) -> httpx.MockTransport:
    return httpx.MockTransport(services)


def test_la_reponse_de_sante_est_du_json_lisible() -> None:
    response = make_client(Services()).get("/health")

    assert response.headers["content-type"].startswith("application/json")
    assert json.loads(response.text)["dependencies"][0]["name"] == "Ollama"
