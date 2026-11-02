"""Seam 1 : la route de question en flux (événements envoyés par le serveur).

Le flux envoie des événements `fragment` (morceaux de réponse), puis un seul
événement `final` (réponse complète nettoyée, Sources citées, indicateur de
refus), ou un événement `error` avec un message lisible.
"""

import json
import socket
from dataclasses import dataclass, replace
from typing import Any

from articles_fixtures import ALL_ARTICLES
from doubles import (
    LexicalEmbedder,
    ScriptedGenerator,
    UnavailableEmbedder,
    UnavailableGenerator,
)
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from test_ask_api import QUESTION_FONDATION, QUESTION_HORS_CORPUS, SEUIL_DE_TEST

from rag_provence.api import create_app
from rag_provence.config import Settings
from rag_provence.pipeline import Rag


@dataclass(frozen=True)
class Event:
    name: str
    data: dict[str, Any]


def parse_events(raw: str) -> list[Event]:
    events: list[Event] = []
    for block in raw.split("\n\n"):
        if not block.strip():
            continue
        name = ""
        data = ""
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data += line.removeprefix("data: ")
        events.append(Event(name, json.loads(data)))
    return events


def stream(client: TestClient, question: str) -> tuple[int, str, list[Event]]:
    response = client.post("/ask/stream", json={"question": question})
    return (
        response.status_code,
        response.headers["content-type"],
        parse_events(response.text),
    )


def make_client(
    reply: str = "Fondé en 1187 [1].",
    generator: Any = None,
    embedder: Any = None,
    **overrides: Any,
) -> tuple[TestClient, ScriptedGenerator | Any]:
    values: dict[str, Any] = {
        "retrieval_candidates": 100,
        "reranking_keep": 100,
        "reranking_enabled": False,
    }
    values.update(overrides)
    settings = replace(Settings(), **values)
    the_generator = generator if generator is not None else ScriptedGenerator(reply)
    the_embedder = embedder if embedder is not None else LexicalEmbedder()
    rag = Rag(embedder=the_embedder, generator=the_generator, settings=settings)
    rag.ingest(ALL_ARTICLES)
    return TestClient(create_app(rag)), the_generator


def test_la_reponse_arrive_en_plusieurs_fragments_puis_un_evenement_final() -> None:
    client, _ = make_client(reply="Le village a été fondé en 1187 [1].")

    status, content_type, events = stream(client, QUESTION_FONDATION)

    assert status == 200
    assert content_type.startswith("text/event-stream")
    names = [e.name for e in events]
    assert names[-1] == "final"
    assert names.count("final") == 1
    assert names.count("fragment") > 1
    assert set(names[:-1]) == {"fragment"}
    streamed = "".join(e.data["text"] for e in events if e.name == "fragment")
    assert streamed == "Le village a été fondé en 1187 [1]."


def test_l_evenement_final_porte_les_sources_citees_et_l_indicateur_de_refus() -> None:
    client, _ = make_client(reply="Le village a été fondé en 1187 [1].")

    _, _, events = stream(client, "Quand le village de Valmorèze a-t-il été fondé ?")

    final = events[-1].data
    assert final["refused"] is False
    assert final["answer"] == "Le village a été fondé en 1187 [1]."
    assert final["sources"] == [
        {
            "number": 1,
            "article_title": "Valmorèze",
            "section_title": "Histoire",
            "article_url": "https://fr.wikipedia.org/wiki/Valmor%C3%A8ze",
            "revision_id": 7100002,
            "permalink": (
                "https://fr.wikipedia.org/w/index.php?title=Valmor%C3%A8ze&oldid=7100002"
            ),
        }
    ]


def test_les_numeros_sans_passage_ne_sont_pas_des_sources_citees_dans_le_flux() -> None:
    client, _ = make_client(
        reply="Vrai [1], inventé [250], groupé [2, 999].",
        retrieval_candidates=5,
        reranking_keep=3,
    )

    _, _, events = stream(client, QUESTION_FONDATION)

    final = events[-1].data
    assert [s["number"] for s in final["sources"]] == [1, 2]
    assert final["answer"] == "Vrai [1], inventé, groupé [2]."


def test_un_refus_par_seuil_produit_l_indicateur_sans_source_ni_generation() -> None:
    client, generator = make_client(min_relevance_score=SEUIL_DE_TEST)

    status, _, events = stream(client, QUESTION_HORS_CORPUS)

    assert status == 200
    assert [e.name for e in events] == ["final"]
    final = events[0].data
    assert final["refused"] is True
    assert final["sources"] == []
    assert final["answer"] == (
        "Je ne trouve pas la réponse à cette question dans les sources."
    )
    assert generator.calls == []


def test_une_reponse_de_refus_du_modele_est_aussi_signalee_sans_source() -> None:
    refusal = "Je ne trouve pas la réponse à cette question dans les sources."
    client, _ = make_client(reply=refusal)

    _, _, events = stream(client, QUESTION_HORS_CORPUS)

    final = events[-1].data
    assert final["refused"] is True
    assert final["sources"] == []
    assert final["answer"] == refusal


def test_ollama_absent_produit_un_message_lisible_dans_le_flux() -> None:
    message = "Ollama ne répond pas : démarrez Ollama, puis réessayez."
    client, _ = make_client(generator=UnavailableGenerator(message))

    status, _, events = stream(client, QUESTION_FONDATION)

    assert status == 200
    assert events[-1].name == "error"
    assert events[-1].data == {"message": message}
    assert "final" not in [e.name for e in events]


def test_une_dependance_absente_avant_la_recherche_produit_aussi_un_message() -> None:
    message = "Ollama ne répond pas : démarrez Ollama, puis réessayez."
    client, generator = make_client(embedder=UnavailableEmbedder(message))

    _, _, events = stream(client, QUESTION_FONDATION)

    assert [e.name for e in events] == ["error"]
    assert events[0].data == {"message": message}
    assert generator.calls == []


def test_une_erreur_inattendue_est_masquee_derriere_un_message_generique() -> None:
    client, _ = make_client(
        generator=UnavailableGenerator("détail technique", unexpected=True)
    )

    _, _, events = stream(client, QUESTION_FONDATION)

    assert events[-1].name == "error"
    assert "détail technique" not in events[-1].data["message"]
    assert events[-1].data["message"].strip() != ""


def test_une_question_vide_est_rejetee_par_la_route_de_flux() -> None:
    client, generator = make_client()

    response = client.post("/ask/stream", json={"question": ""})

    assert response.status_code == 422
    assert generator.calls == []


def closed_local_url() -> str:
    """Adresse locale sur laquelle rien n'écoute (un Qdrant éteint)."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def rag_with_qdrant_down() -> Rag:
    return Rag(
        embedder=LexicalEmbedder(),
        generator=ScriptedGenerator(),
        settings=replace(Settings(), reranking_enabled=False),
        qdrant_client=QdrantClient(url=closed_local_url()),
    )


def test_qdrant_absent_produit_un_message_lisible_dans_le_flux() -> None:
    client = TestClient(create_app(rag_with_qdrant_down()))

    _, _, events = stream(client, QUESTION_FONDATION)

    assert [e.name for e in events] == ["error"]
    message = events[0].data["message"]
    assert "Qdrant" in message
    assert "docker compose up -d" in message


def test_qdrant_absent_donne_un_503_lisible_sur_la_route_non_streamee() -> None:
    client = TestClient(create_app(rag_with_qdrant_down()))

    response = client.post("/ask", json={"question": QUESTION_FONDATION})

    assert response.status_code == 503
    assert "docker compose up -d" in response.json()["detail"]


def test_la_route_non_streamee_reste_disponible() -> None:
    client, _ = make_client(reply="Fondé en 1187 [1].")

    response = client.post("/ask", json={"question": QUESTION_FONDATION})

    assert response.status_code == 200
    assert response.json()["answer"] == "Fondé en 1187 [1]."


def test_le_flux_traite_une_phrase_de_refus_alteree_comme_un_refus() -> None:
    refusal = "Je ne trouve pas la réponse à cette question dans les sources."
    client, _ = make_client(reply=f"{refusal} [1]")

    _, _, events = stream(client, QUESTION_HORS_CORPUS)

    final = events[-1].data
    assert final["refused"] is True
    assert final["sources"] == []
