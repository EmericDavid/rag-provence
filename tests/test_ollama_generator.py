"""Adaptateur de génération Ollama, avec un transport httpx simulé.

Les tests vérifient la forme de la requête (modèle, contexte fixé, température,
graine, absence de flux, Passages numérotés dans l'ordre) et la lecture de la
réponse. Ils ne jugent pas la qualité des réponses du modèle.
"""

import json
from typing import Any

import httpx
import pytest

from rag_provence.errors import DependencyError
from rag_provence.ollama import OllamaGenerator
from rag_provence.passages import Passage

LLM_MODEL = "ministral-3:8b"

PASSAGES = [
    Passage("Avignon", "Histoire", 1, 10, "Les papes y résident au XIVe siècle."),
    Passage("Pont d'Avignon", "Introduction", 2, 20, "Le pont franchit le Rhône."),
]


class FakeChat:
    def __init__(self, reply: str = "Réponse [1].", status: int = 200) -> None:
        self.requests: list[httpx.Request] = []
        self._reply = reply
        self._status = status

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._status != 200:
            return httpx.Response(self._status, json={"error": "model not found"})
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": self._reply}, "done": True},
        )

    def body(self) -> dict[str, Any]:
        assert len(self.requests) == 1
        body: dict[str, Any] = json.loads(self.requests[0].content)
        return body


def make_generator(fake: FakeChat, **kwargs: Any) -> OllamaGenerator:
    values: dict[str, Any] = {
        "base_url": "http://ollama.test",
        "model": LLM_MODEL,
        "context_tokens": 8192,
        "temperature": 0.0,
        "seed": 42,
    }
    values.update(kwargs)
    return OllamaGenerator(transport=httpx.MockTransport(fake), **values)


def test_la_requete_fixe_le_modele_le_contexte_la_temperature_et_la_graine() -> None:
    fake = FakeChat()

    make_generator(fake).generate("Qui a vécu à Avignon ?", PASSAGES)

    assert str(fake.requests[0].url) == "http://ollama.test/api/chat"
    body = fake.body()
    assert body["model"] == LLM_MODEL
    assert body["options"] == {"num_ctx": 8192, "temperature": 0.0, "seed": 42}


def test_la_reponse_n_est_pas_diffusee_et_la_reflexion_est_desactivee() -> None:
    fake = FakeChat()

    make_generator(fake).generate("Question ?", PASSAGES)

    body = fake.body()
    assert body["stream"] is False
    assert body["think"] is False


def test_le_contexte_vient_du_reglage_et_non_du_defaut_d_ollama() -> None:
    fake = FakeChat()

    make_generator(fake, context_tokens=16384).generate("Question ?", PASSAGES)

    assert fake.body()["options"]["num_ctx"] == 16384


def test_les_passages_sont_numerotes_dans_l_ordre_avec_leur_article_et_section() -> None:
    fake = FakeChat()

    make_generator(fake).generate("Qui a vécu à Avignon ?", PASSAGES)

    messages = fake.body()["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    first = user.index("[1]")
    second = user.index("[2]")
    assert first < second
    assert "Avignon > Histoire" in user[first:second]
    assert "Les papes y résident au XIVe siècle." in user[first:second]
    assert "Pont d'Avignon > Introduction" in user[second:]
    assert "Le pont franchit le Rhône." in user[second:]
    assert "Qui a vécu à Avignon ?" in user


def test_le_prompt_systeme_impose_les_regles_de_reponse() -> None:
    fake = FakeChat()

    make_generator(fake).generate("Question ?", PASSAGES)

    system = fake.body()["messages"][0]["content"]
    # Répondre en français, uniquement à partir des Passages numérotés, citer
    # par [n], et refuser avec la phrase de refus quand ils ne suffisent pas.
    assert "français" in system
    assert "Passages" in system
    assert "[n]" in system
    assert "Je ne trouve pas la réponse à cette question dans les sources." in system


def test_le_texte_de_la_reponse_est_renvoye() -> None:
    fake = FakeChat(reply="Les papes ont résidé à Avignon [1].")

    reply = make_generator(fake).generate("Question ?", PASSAGES)

    assert reply == "Les papes ont résidé à Avignon [1]."


def test_un_modele_de_generation_absent_est_signale() -> None:
    fake = FakeChat(status=404)

    with pytest.raises(DependencyError) as error:
        make_generator(fake).generate("Question ?", PASSAGES)

    assert f"ollama pull {LLM_MODEL}" in str(error.value)
