"""Ingestion : découpe les articles en Passages, les embedde par lots et les indexe.

L'ingestion est relançable. Un article est déjà indexé quand les points de la
collection pour sa page sont exactement ceux de ses Passages actuels (même
Révision, même découpage). Dans ce cas rien n'est recalculé ni réécrit ; sinon,
ses Passages sont embeddés puis écrits d'un seul bloc, et les points périmés de
la page (autre Révision, autre découpage) sont supprimés ensuite : une
interruption laisse au pire des points périmés, que la relance supprime, jamais
un article indexé à moitié. Le modèle d'embeddings est vérifié avant tout calcul
(voir `PassageStore.check_model`).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rag_provence.articles import Article
from rag_provence.config import Settings
from rag_provence.corpus.manifest import Manifest
from rag_provence.passages import Passage, split_article
from rag_provence.ports import Embedder
from rag_provence.store import PassageStore, point_ids


@dataclass(frozen=True)
class IngestionProgress:
    """État après chaque lot écrit (et une fois au début si rien n'est à faire)."""

    articles_done: int
    articles_total: int
    passages_done: int
    passages_total: int


@dataclass(frozen=True)
class IngestionReport:
    articles: int
    articles_indexed: int
    articles_unchanged: int
    passages: int
    passages_embedded: int
    passages_unchanged: int
    seconds: float

    @property
    def unchanged(self) -> bool:
        """Vrai quand l'index était déjà à jour : rien n'a été calculé ni écrit."""
        return self.passages_embedded == 0 and self.articles_indexed == 0


ProgressCallback = Callable[[IngestionProgress], None]


@dataclass(frozen=True)
class _Pending:
    article: Article
    passages: list[Passage]
    ids: list[str]


def ingest_articles(
    articles: Sequence[Article],
    *,
    embedder: Embedder,
    store: PassageStore,
    settings: Settings,
    clock: Callable[[], float],
    progress: ProgressCallback | None = None,
) -> IngestionReport:
    started = clock()
    store.check_model()
    indexed = store.indexed_point_ids()

    pending: list[_Pending] = []
    articles_unchanged = 0
    passages_total = 0
    passages_unchanged = 0
    for article in articles:
        passages = split_article(
            article, settings.passage_max_chars, settings.passage_overlap_chars
        )
        ids = point_ids(passages)
        passages_total += len(passages)
        if indexed.get(article.page_id, set()) == set(ids):
            articles_unchanged += 1
            passages_unchanged += len(passages)
        else:
            pending.append(_Pending(article, passages, ids))

    articles_done = articles_unchanged
    passages_done = passages_unchanged

    def notify() -> None:
        if progress is not None:
            progress(
                IngestionProgress(
                    articles_done=articles_done,
                    articles_total=len(articles),
                    passages_done=passages_done,
                    passages_total=passages_total,
                )
            )

    if not pending:
        notify()
    passages_embedded = 0
    for batch in _batches(pending, settings.embedding_batch_size):
        batch_passages = [p for item in batch for p in item.passages]
        if batch_passages:
            vectors = embedder.embed_documents([p.indexed_text for p in batch_passages])
            store.upsert(batch_passages, vectors)
        stale = [
            point_id
            for item in batch
            for point_id in indexed.get(item.article.page_id, set())
            if point_id not in set(item.ids)
        ]
        store.delete_points(stale)
        articles_done += len(batch)
        passages_done += len(batch_passages)
        passages_embedded += len(batch_passages)
        notify()

    return IngestionReport(
        articles=len(articles),
        articles_indexed=len(pending),
        articles_unchanged=articles_unchanged,
        passages=passages_total,
        passages_embedded=passages_embedded,
        passages_unchanged=passages_unchanged,
        seconds=clock() - started,
    )


def _batches(items: list[_Pending], target_passages: int) -> list[list[_Pending]]:
    """Regroupe des articles entiers jusqu'à atteindre `target_passages` Passages.

    Un article n'est jamais réparti sur deux lots : un article plus long que le
    lot forme un lot à lui seul.
    """
    batches: list[list[_Pending]] = []
    current: list[_Pending] = []
    count = 0
    for item in items:
        current.append(item)
        count += len(item.passages)
        if count >= target_passages:
            batches.append(current)
            current, count = [], 0
    if current:
        batches.append(current)
    return batches


@dataclass(frozen=True)
class ManifestSelection:
    """Articles téléchargés qui correspondent au Manifeste, et ceux qui manquent."""

    articles: list[Article]
    # Titres des entrées du Manifeste sans texte téléchargé.
    not_downloaded: list[str]
    # Titres des entrées dont le texte téléchargé est d'une autre Révision.
    other_revision: list[str]
    # Textes téléchargés qui ne figurent pas dans le Manifeste (ignorés).
    outside_manifest: int


def select_by_manifest(
    manifest: Manifest, downloaded: Sequence[Article]
) -> ManifestSelection:
    by_page = {article.page_id: article for article in downloaded}
    selected: list[Article] = []
    not_downloaded: list[str] = []
    other_revision: list[str] = []
    for entry in manifest.entries:
        article = by_page.get(entry.page_id)
        if article is None:
            not_downloaded.append(entry.title)
        elif article.revision_id != entry.revision_id:
            other_revision.append(entry.title)
        else:
            selected.append(article)
    listed = {entry.page_id for entry in manifest.entries}
    outside = sum(1 for article in downloaded if article.page_id not in listed)
    return ManifestSelection(selected, not_downloaded, other_revision, outside)
