"""Adaptateur d'embeddings Ollama, avec un transport httpx simulé.

Les tests vérifient la forme des requêtes envoyées à Ollama et la lecture de ses
réponses, jamais la qualité des vecteurs.
"""

import json
from typing import Any

import httpx
import pytest

from rag_provence.errors import DependencyError
from rag_provence.ollama import OllamaEmbedder

EMBEDDING_MODEL = "qwen3-embedding:0.6b"


class FakeOllama:
    """Serveur Ollama simulé : enregistre les requêtes, répond avec un script."""

    def __init__(
        self,
        response: httpx.Response | None = None,
        failures: list[httpx.Response] | None = None,
    ) -> None:
        self.requests: list[httpx.Request] = []
        self._response = response
        # Réponses d'erreur rendues d'abord, une par requête.
        self._failures = list(failures or [])

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._failures:
            return self._failures.pop(0)
        if self._response is not None:
            return self._response
        body = json.loads(request.content)
        inputs = body["input"]
        texts = [inputs] if isinstance(inputs, str) else inputs
        # Un vecteur de deux composantes par texte : (longueur du texte, 1).
        return httpx.Response(
            200, json={"embeddings": [[float(len(text)), 1.0] for text in texts]}
        )

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]


def make_embedder(fake: FakeOllama, **kwargs: Any) -> OllamaEmbedder:
    return OllamaEmbedder(
        base_url="http://ollama.test",
        model=EMBEDDING_MODEL,
        transport=fake.transport(),
        **kwargs,
    )


def test_une_question_est_envoyee_avec_l_instruction_de_requete_de_l_editeur() -> None:
    fake = FakeOllama()

    vector = make_embedder(fake).embed_query(
        "Où se trouve Avignon ?", "Retrouver des passages qui répondent"
    )

    assert str(fake.requests[0].url) == "http://ollama.test/api/embed"
    [body] = fake.bodies()
    assert body["model"] == EMBEDDING_MODEL
    # Format décrit par Qwen : « Instruct: ... » puis « Query: ... », sans
    # espace après les deux-points de Query.
    assert body["input"] == [
        "Instruct: Retrouver des passages qui répondent\nQuery:Où se trouve Avignon ?"
    ]
    assert vector == [float(len(body["input"][0])), 1.0]


def test_une_question_sans_instruction_est_envoyee_telle_quelle() -> None:
    fake = FakeOllama()

    make_embedder(fake).embed_query("Où se trouve Avignon ?")

    assert fake.bodies()[0]["input"] == ["Où se trouve Avignon ?"]


def test_les_passages_sont_envoyes_en_lot_sans_instruction_et_dans_l_ordre() -> None:
    fake = FakeOllama()
    texts = ["Avignon > Histoire\nTexte un", "Avignon > Pont\nTexte deux"]

    vectors = make_embedder(fake).embed_documents(texts)

    assert len(fake.requests) == 1
    assert fake.bodies()[0]["input"] == texts
    assert vectors == [[float(len(text)), 1.0] for text in texts]


def test_un_grand_nombre_de_passages_est_envoye_par_lots_dans_l_ordre() -> None:
    fake = FakeOllama()
    texts = [f"passage {n}" for n in range(7)]

    vectors = make_embedder(fake, batch_size=3).embed_documents(texts)

    assert [len(body["input"]) for body in fake.bodies()] == [3, 3, 1]
    assert vectors == [[float(len(text)), 1.0] for text in texts]


def test_aucun_texte_n_envoie_aucune_requete() -> None:
    fake = FakeOllama()

    assert make_embedder(fake).embed_documents([]) == []
    assert fake.requests == []


def test_un_modele_absent_est_signale_avec_la_commande_pour_le_telecharger() -> None:
    fake = FakeOllama(
        httpx.Response(404, json={"error": f"model '{EMBEDDING_MODEL}' not found"})
    )

    with pytest.raises(DependencyError) as error:
        make_embedder(fake).embed_query("Question ?")

    assert f"ollama pull {EMBEDDING_MODEL}" in str(error.value)


def test_un_ollama_injoignable_est_signale_en_francais() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    embedder = OllamaEmbedder(
        base_url="http://ollama.test",
        model=EMBEDDING_MODEL,
        transport=httpx.MockTransport(refuse),
    )

    with pytest.raises(DependencyError) as error:
        embedder.embed_query("Question ?")

    message = str(error.value)
    assert "Ollama" in message and "http://ollama.test" in message


def test_une_reponse_sans_le_bon_nombre_de_vecteurs_est_refusee() -> None:
    fake = FakeOllama(httpx.Response(200, json={"embeddings": [[1.0, 2.0]]}))

    with pytest.raises(DependencyError):
        make_embedder(fake).embed_documents(["un", "deux"])


# Erreur relevée pendant l'ingestion complète : Ollama n'a pas pu
# joindre son propre processus d'inférence, Windows ayant réutilisé un port trop tôt.
PORT_REUSE_ERROR = httpx.Response(
    400,
    json={
        "error": 'health resp: Get "http://127.0.0.1:51388/health": dial tcp '
        "127.0.0.1:51388: connectex: Only one usage of each socket address "
        "(protocol/network address/port) is normally permitted."
    },
)


def test_une_erreur_passagere_a_l_indexation_est_suivie_d_une_nouvelle_tentative(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeOllama(failures=[PORT_REUSE_ERROR])
    waits: list[float] = []

    vectors = make_embedder(fake, sleep=waits.append).embed_documents(["un"])

    assert vectors == [[2.0, 1.0]]
    assert [body["input"] for body in fake.bodies()] == [["un"], ["un"]]
    assert len(waits) == 1
    assert "Nouvelle tentative 1 sur" in caplog.text


def test_une_erreur_qui_persiste_est_signalee_apres_plus_de_deux_minutes_d_attente() -> (
    None
):
    fake = FakeOllama(PORT_REUSE_ERROR)
    waits: list[float] = []

    with pytest.raises(DependencyError, match="Only one usage"):
        make_embedder(fake, sleep=waits.append).embed_documents(["un"])

    # Plus long que le temps pendant lequel Windows retient un port fermé.
    assert sum(waits) > 120
    assert len(fake.requests) == len(waits) + 1


def test_une_question_signale_l_erreur_sans_attendre() -> None:
    fake = FakeOllama(PORT_REUSE_ERROR)
    waits: list[float] = []

    with pytest.raises(DependencyError):
        make_embedder(fake, sleep=waits.append).embed_query("Question ?")

    assert (len(fake.requests), waits) == (1, [])


def test_un_modele_absent_n_est_pas_redemande_a_l_indexation() -> None:
    fake = FakeOllama(httpx.Response(404, json={"error": "model not found"}))
    waits: list[float] = []

    with pytest.raises(DependencyError, match="ollama pull"):
        make_embedder(fake, sleep=waits.append).embed_documents(["un"])

    assert (len(fake.requests), waits) == (1, [])


def test_une_autre_erreur_d_ollama_est_signalee_sans_attendre() -> None:
    fake = FakeOllama(httpx.Response(500, json={"error": "model failed to load"}))
    waits: list[float] = []

    with pytest.raises(DependencyError, match="model failed to load"):
        make_embedder(fake, sleep=waits.append).embed_documents(["un"])

    assert (len(fake.requests), waits) == (1, [])
