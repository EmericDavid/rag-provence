"""Adaptateur de génération Ollama en flux, avec un transport httpx simulé.

Ollama répond en lignes JSON, une par fragment. Les tests vérifient la forme de
la requête (flux demandé, mêmes réglages que sans flux), la lecture des
fragments dans l'ordre et les messages d'action quand un service manque.
"""

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from rag_provence.errors import DependencyError
from rag_provence.ollama import OllamaGenerator
from rag_provence.passages import Passage

LLM_MODEL = "ministral-3:8b"

PASSAGES = [
    Passage("Avignon", "Histoire", 1, 10, "Les papes y résident au XIVe siècle."),
]


def ndjson(*fragments: str) -> bytes:
    lines = [
        {"message": {"role": "assistant", "content": text}, "done": False}
        for text in fragments
    ]
    lines.append({"message": {"role": "assistant", "content": ""}, "done": True})
    return "".join(json.dumps(line) + "\n" for line in lines).encode("utf-8")


class BrokenStream(httpx.SyncByteStream):
    """Flux qui s'interrompt après un premier fragment (Ollama arrêté en cours de route)."""

    def __iter__(self) -> Iterator[bytes]:
        yield (
            json.dumps({"message": {"content": "Début"}, "done": False}) + "\n"
        ).encode("utf-8")
        raise httpx.ReadError("connexion coupée")


class FakeStreamingChat:
    def __init__(self, response: httpx.Response | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self._response = response

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._response is not None:
            return self._response
        return httpx.Response(200, content=ndjson("Les papes ", "à Avignon ", "[1]."))

    def body(self) -> dict[str, Any]:
        assert len(self.requests) == 1
        body: dict[str, Any] = json.loads(self.requests[0].content)
        return body


def make_generator(fake: Any) -> OllamaGenerator:
    return OllamaGenerator(
        base_url="http://ollama.test",
        model=LLM_MODEL,
        context_tokens=8192,
        temperature=0.0,
        seed=42,
        transport=httpx.MockTransport(fake),
    )


def test_les_fragments_arrivent_dans_l_ordre() -> None:
    fake = FakeStreamingChat()

    fragments = list(make_generator(fake).stream("Question ?", PASSAGES))

    assert [f for f in fragments if f] == ["Les papes ", "à Avignon ", "[1]."]


def test_la_requete_demande_le_flux_avec_les_memes_reglages_que_sans_flux() -> None:
    fake = FakeStreamingChat()

    list(make_generator(fake).stream("Question ?", PASSAGES))

    assert str(fake.requests[0].url) == "http://ollama.test/api/chat"
    body = fake.body()
    assert body["stream"] is True
    assert body["think"] is False
    assert body["model"] == LLM_MODEL
    assert body["options"] == {"num_ctx": 8192, "temperature": 0.0, "seed": 42}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_ollama_absent_est_signale_en_francais() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refusé", request=request)

    with pytest.raises(DependencyError) as error:
        list(make_generator(refuse).stream("Question ?", PASSAGES))

    assert "démarrez Ollama" in str(error.value)


def test_un_modele_de_generation_absent_est_signale() -> None:
    fake = FakeStreamingChat(
        httpx.Response(404, json={"error": "model 'x' not found"})
    )

    with pytest.raises(DependencyError) as error:
        list(make_generator(fake).stream("Question ?", PASSAGES))

    assert f"ollama pull {LLM_MODEL}" in str(error.value)


def test_une_erreur_envoyee_par_ollama_dans_le_flux_est_signalee() -> None:
    content = (
        json.dumps({"message": {"content": "Début"}, "done": False})
        + "\n"
        + json.dumps({"error": "out of memory"})
        + "\n"
    ).encode("utf-8")
    fake = FakeStreamingChat(httpx.Response(200, content=content))

    received: list[str] = []
    with pytest.raises(DependencyError) as error:
        for fragment in make_generator(fake).stream("Question ?", PASSAGES):
            received.append(fragment)

    assert received == ["Début"]
    assert "out of memory" in str(error.value)


def test_un_flux_coupe_en_cours_de_route_est_signale_en_francais() -> None:
    fake = FakeStreamingChat(httpx.Response(200, stream=BrokenStream()))

    received: list[str] = []
    with pytest.raises(DependencyError) as error:
        for fragment in make_generator(fake).stream("Question ?", PASSAGES):
            received.append(fragment)

    assert received == ["Début"]
    assert "Ollama" in str(error.value)
