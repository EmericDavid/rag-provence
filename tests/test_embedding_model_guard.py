"""Seam 1 : changer de modèle d'embeddings impose une réindexation explicite.

Le modèle et la dimension des vecteurs sont enregistrés dans la collection.
La collection refuse d'être mélangée, avec un message qui dit quoi
faire. Qdrant est en mémoire, partagé entre les deux assemblages.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pytest
from articles_fixtures import ALL_ARTICLES, VALMORIANE
from doubles import LexicalEmbedder, ScriptedGenerator
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from rag_provence.api import create_app
from rag_provence.config import Settings
from rag_provence.errors import EmbeddingModelMismatchError
from rag_provence.pipeline import Rag
from rag_provence.store import create_memory_client

QUESTION = "Quand le village de Valmoriane a-t-il été fondé ?"


def make_rag(client: QdrantClient, embedding_model: str, **overrides: Any) -> Rag:
    settings = replace(
        Settings(),
        embedding_model=embedding_model,
        retrieval_candidates=100,
        reranking_keep=100,
        reranking_enabled=False,
        **overrides,
    )
    return Rag(
        embedder=LexicalEmbedder(),
        generator=ScriptedGenerator(),
        settings=settings,
        qdrant_client=client,
    )


def test_relancer_l_ingestion_avec_le_meme_modele_reste_permis() -> None:
    client = create_memory_client()
    rag = make_rag(client, "modele-a")
    rag.ingest(ALL_ARTICLES)

    rag.ingest(ALL_ARTICLES)

    assert not rag.ask(QUESTION).refused


def test_un_autre_modele_d_embeddings_refuse_l_ingestion_et_demande_une_reindexation() -> (
    None
):
    client = create_memory_client()
    make_rag(client, "modele-a").ingest(ALL_ARTICLES)

    with pytest.raises(EmbeddingModelMismatchError) as error:
        make_rag(client, "modele-b").ingest(ALL_ARTICLES)

    message = str(error.value)
    assert "modele-a" in message and "modele-b" in message
    assert "réindex" in message.lower()


class CountingEmbedder(LexicalEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.documents_embedded = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents_embedded += len(texts)
        return super().embed_documents(texts)


def test_le_refus_a_lieu_avant_de_calculer_les_embeddings() -> None:
    client = create_memory_client()
    make_rag(client, "modele-a").ingest(ALL_ARTICLES)
    embedder = CountingEmbedder()
    rag_b = Rag(
        embedder=embedder,
        generator=ScriptedGenerator(),
        settings=replace(Settings(), embedding_model="modele-b", reranking_enabled=False),
        qdrant_client=client,
    )

    with pytest.raises(EmbeddingModelMismatchError):
        rag_b.ingest(ALL_ARTICLES)

    assert embedder.documents_embedded == 0


def test_une_question_posee_avec_un_autre_modele_est_refusee_par_l_api_avec_le_message() -> (
    None
):
    client = create_memory_client()
    make_rag(client, "modele-a").ingest(ALL_ARTICLES)
    other = TestClient(create_app(make_rag(client, "modele-b")))

    response = other.post("/ask", json={"question": QUESTION})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "modele-a" in detail and "modele-b" in detail
    assert "réindex" in detail.lower()


def test_la_reindexation_explicite_remplace_l_index_par_celui_du_nouveau_modele() -> (
    None
):
    client = create_memory_client()
    make_rag(client, "modele-a").ingest(ALL_ARTICLES)
    rag_b = make_rag(client, "modele-b")

    rag_b.reindex([VALMORIANE])

    # Seul l'article réindexé reste : l'ancien index a été remplacé, pas complété,
    # même pour une question qui vise un autre article.
    answer = rag_b.ask("Où se trouve Valmorèze ?")
    assert answer.sources
    assert {s.article_title for s in answer.sources} == {VALMORIANE.title}


def test_le_modele_d_origine_ne_peut_plus_ecrire_apres_une_reindexation() -> None:
    client = create_memory_client()
    make_rag(client, "modele-a").ingest(ALL_ARTICLES)
    make_rag(client, "modele-b").reindex(ALL_ARTICLES)

    with pytest.raises(EmbeddingModelMismatchError):
        make_rag(client, "modele-a").ingest(ALL_ARTICLES)


def test_une_collection_sans_modele_enregistre_est_consideree_incompatible() -> None:
    from qdrant_client import models

    client = create_memory_client()
    client.create_collection(
        Settings().qdrant_collection,
        vectors_config=models.VectorParams(size=512, distance=models.Distance.COSINE),
    )

    with pytest.raises(EmbeddingModelMismatchError) as error:
        make_rag(client, "modele-a").ingest(ALL_ARTICLES)

    assert "réindex" in str(error.value).lower()
