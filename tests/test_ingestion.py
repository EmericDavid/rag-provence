"""Seam 1 : l'ingestion du Corpus, relançable, avec progression et bilan.

Qdrant est en mémoire et les embeddings sont une doublure déterministe. Le
contenu de l'index se lit avec le client Qdrant lui-même, qui fait partie du
montage de ce seam.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pytest
from articles_fixtures import ALL_ARTICLES, VALMORIANE, VALMOREZE
from doubles import LexicalEmbedder, ScriptedGenerator
from qdrant_client import QdrantClient

from rag_provence.articles import Article
from rag_provence.config import Settings
from rag_provence.errors import DependencyError, EmbeddingModelMismatchError
from rag_provence.ingestion import IngestionProgress
from rag_provence.pipeline import Rag
from rag_provence.store import create_memory_client

COLLECTION = Settings().qdrant_collection
# Petits Passages pour que chaque article en produise plusieurs.
SMALL_PASSAGES: dict[str, Any] = {"passage_max_chars": 300, "passage_overlap_chars": 50}


class CountingEmbedder(LexicalEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.documents_embedded = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents_embedded += len(texts)
        return super().embed_documents(texts)


class FailingAfterEmbedder(CountingEmbedder):
    """Lève une erreur d'Ollama dès que `limit` textes ont été embeddés."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self._limit = limit

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.documents_embedded + len(texts) > self._limit:
            raise DependencyError("Ollama ne répond pas (simulé).")
        return super().embed_documents(texts)


class StepClock:
    """Horloge simulée : chaque lecture avance de `step` secondes."""

    def __init__(self, step: float) -> None:
        self._now = 0.0
        self._step = step

    def __call__(self) -> float:
        self._now += self._step
        return self._now


def make_rag(
    client: QdrantClient,
    embedder: LexicalEmbedder | None = None,
    embedding_model: str = "modele-a",
    clock: StepClock | None = None,
    **overrides: Any,
) -> Rag:
    settings = replace(
        Settings(),
        embedding_model=embedding_model,
        retrieval_candidates=100,
        reranking_keep=100,
        reranking_enabled=False,
        **overrides,
    )
    return Rag(
        embedder=embedder if embedder is not None else LexicalEmbedder(),
        generator=ScriptedGenerator(),
        settings=settings,
        qdrant_client=client,
        clock=clock if clock is not None else StepClock(1.0),
    )


def index_content(client: QdrantClient) -> dict[str, tuple[dict[str, Any], list[float]]]:
    """Tous les points de la collection : identifiant, payload et vecteur."""
    points, _ = client.scroll(
        COLLECTION, limit=100_000, with_payload=True, with_vectors=True
    )
    return {
        str(point.id): (dict(point.payload or {}), list(point.vector))  # type: ignore[arg-type]
        for point in points
    }


def test_le_bilan_donne_le_nombre_d_articles_et_de_passages() -> None:
    client = create_memory_client()
    rag = make_rag(client, **SMALL_PASSAGES)

    report = rag.ingest(ALL_ARTICLES)

    assert report.articles == len(ALL_ARTICLES)
    assert report.articles_indexed == len(ALL_ARTICLES)
    assert report.articles_unchanged == 0
    assert report.passages == len(index_content(client))
    assert report.passages > report.articles
    assert report.passages_embedded == report.passages
    assert report.passages_unchanged == 0


def test_le_bilan_donne_la_duree_mesuree_par_l_horloge() -> None:
    rag = make_rag(create_memory_client(), clock=StepClock(2.5))

    report = rag.ingest(ALL_ARTICLES)

    # Une lecture au début, une à la fin : un seul pas d'horloge d'écart.
    assert report.seconds == pytest.approx(2.5)


def test_relancee_sur_les_memes_revisions_l_ingestion_ne_change_pas_l_index_et_le_dit() -> (
    None
):
    client = create_memory_client()
    embedder = CountingEmbedder()
    rag = make_rag(client, embedder, **SMALL_PASSAGES)
    first = rag.ingest(ALL_ARTICLES)
    before = index_content(client)
    embedded_by_first_run = embedder.documents_embedded

    second = rag.ingest(ALL_ARTICLES)

    assert index_content(client) == before
    assert embedder.documents_embedded == embedded_by_first_run
    assert second.unchanged
    assert second.articles_indexed == 0
    assert second.articles_unchanged == len(ALL_ARTICLES)
    assert second.passages_embedded == 0
    assert second.passages_unchanged == first.passages
    assert not first.unchanged


def test_une_nouvelle_revision_ne_recalcule_que_son_article_et_remplace_l_ancienne() -> (
    None
):
    client = create_memory_client()
    embedder = CountingEmbedder()
    rag = make_rag(client, embedder, **SMALL_PASSAGES)
    rag.ingest(ALL_ARTICLES)
    embedded_before = embedder.documents_embedded
    revised = replace(
        VALMOREZE,
        revision_id=VALMOREZE.revision_id + 1,
        text=VALMOREZE.text.replace("1342", "1343"),
    )

    report = rag.ingest([VALMORIANE, revised, ALL_ARTICLES[2]])

    assert report.articles_indexed == 1
    assert report.articles_unchanged == 2
    assert embedder.documents_embedded - embedded_before == report.passages_embedded
    revisions = {
        payload["revision_id"]
        for payload, _ in index_content(client).values()
        if payload["page_id"] == VALMOREZE.page_id
    }
    assert revisions == {revised.revision_id}
    # Aucun Passage de l'ancienne Révision ne reste : ni points orphelins, ni doublons.
    assert report.passages == len(index_content(client))


def test_une_autre_taille_de_passages_recalcule_les_articles_concernes() -> None:
    client = create_memory_client()
    embedder = CountingEmbedder()
    make_rag(client, embedder, **SMALL_PASSAGES).ingest(ALL_ARTICLES)
    embedded_before = embedder.documents_embedded

    report = make_rag(
        client, embedder, passage_max_chars=200, passage_overlap_chars=40
    ).ingest(ALL_ARTICLES)

    assert not report.unchanged
    assert embedder.documents_embedded > embedded_before
    assert report.passages == len(index_content(client))


def test_une_ingestion_interrompue_reprend_sans_recalculer_ce_qui_est_indexe() -> None:
    client = create_memory_client()
    reference = create_memory_client()
    make_rag(reference, **SMALL_PASSAGES).ingest(ALL_ARTICLES)
    total = len(index_content(reference))
    # Assez pour indexer au moins un article entier, pas pour tous.
    interrupted = FailingAfterEmbedder(limit=total - 1)

    with pytest.raises(DependencyError):
        make_rag(
            client, interrupted, embedding_batch_size=4, **SMALL_PASSAGES
        ).ingest(ALL_ARTICLES)

    partial = len(index_content(client))
    assert 0 < partial < total
    resumed = CountingEmbedder()
    report = make_rag(
        client, resumed, embedding_batch_size=4, **SMALL_PASSAGES
    ).ingest(ALL_ARTICLES)

    assert resumed.documents_embedded == total - partial
    assert report.passages_unchanged == partial
    assert index_content(client) == index_content(reference)


def test_un_article_n_est_jamais_a_moitie_indexe() -> None:
    client = create_memory_client()
    # Lots d'un seul Passage : l'article découpé en plusieurs Passages ne doit
    # pourtant être écrit qu'en entier.
    interrupted = FailingAfterEmbedder(limit=2)

    with pytest.raises(DependencyError):
        make_rag(
            client, interrupted, embedding_batch_size=1, **SMALL_PASSAGES
        ).ingest([VALMORIANE])

    assert not client.collection_exists(COLLECTION) or not index_content(client)


def test_la_progression_est_signalee_article_apres_article_jusqu_au_total() -> None:
    events: list[IngestionProgress] = []
    rag = make_rag(create_memory_client(), embedding_batch_size=4, **SMALL_PASSAGES)

    report = rag.ingest(ALL_ARTICLES, progress=events.append)

    assert len(events) >= 2
    done = [event.articles_done for event in events]
    assert done == sorted(done)
    assert events[-1].articles_done == len(ALL_ARTICLES)
    assert events[-1].articles_total == len(ALL_ARTICLES)
    assert events[-1].passages_done == report.passages


def test_une_ingestion_sans_rien_a_faire_signale_quand_meme_la_fin() -> None:
    rag = make_rag(create_memory_client())
    rag.ingest(ALL_ARTICLES)
    events: list[IngestionProgress] = []

    rag.ingest(ALL_ARTICLES, progress=events.append)

    assert events
    assert events[-1].articles_done == len(ALL_ARTICLES)


def test_une_liste_vide_donne_un_bilan_vide() -> None:
    report = make_rag(create_memory_client()).ingest([])

    assert report.articles == 0
    assert report.passages == 0
    assert report.unchanged


def test_un_article_sans_passage_ne_fait_pas_echouer_l_ingestion() -> None:
    empty = Article(title="Vide", page_id=900009, revision_id=7100009, text="")
    rag = make_rag(create_memory_client())

    report = rag.ingest([empty, VALMORIANE])

    assert report.articles == 2
    assert report.passages_embedded == report.passages > 0


def test_la_reindexation_recalcule_tout_et_renvoie_le_bilan() -> None:
    client = create_memory_client()
    make_rag(client, embedding_model="modele-a").ingest(ALL_ARTICLES)
    embedder = CountingEmbedder()
    rag_b = make_rag(client, embedder, embedding_model="modele-b")

    report = rag_b.reindex(ALL_ARTICLES)

    assert report.passages_embedded == report.passages == embedder.documents_embedded
    assert report.passages_unchanged == 0
    assert {
        payload["page_id"] for payload, _ in index_content(client).values()
    } == {a.page_id for a in ALL_ARTICLES}


def test_un_autre_modele_est_refuse_meme_pour_une_ingestion_qui_serait_inchangee() -> (
    None
):
    client = create_memory_client()
    make_rag(client, embedding_model="modele-a").ingest(ALL_ARTICLES)
    embedder = CountingEmbedder()

    with pytest.raises(EmbeddingModelMismatchError):
        make_rag(client, embedder, embedding_model="modele-b").ingest(ALL_ARTICLES)

    assert embedder.documents_embedded == 0


def test_l_index_apres_reprise_repond_comme_apres_une_ingestion_complete() -> None:
    client = create_memory_client()
    rag = make_rag(client, **SMALL_PASSAGES)
    rag.ingest([VALMORIANE])
    rag.ingest(ALL_ARTICLES)

    answer = rag.ask("Quand le village de Valmoriane a-t-il été fondé ?")

    assert not answer.refused
    assert answer.sources
