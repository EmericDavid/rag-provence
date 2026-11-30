"""Magasin vectoriel des Passages, sur Qdrant."""

import hashlib
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from rag_provence.errors import DependencyError, EmbeddingModelMismatchError
from rag_provence.passages import Passage

# Espace de noms fixe : les identifiants de points sont dérivés du contenu, donc
# réindexer les mêmes Révisions réécrit les mêmes points.
_POINT_NAMESPACE = uuid.UUID("6f0d1c1e-3f57-4b1a-9a3e-2d6d7a5c9e10")


@dataclass(frozen=True)
class RetrievedPassage:
    passage: Passage
    score: float


def create_memory_client() -> QdrantClient:
    """Client Qdrant en mémoire, pour les tests."""
    return QdrantClient(":memory:")


def create_server_client(url: str) -> QdrantClient:
    """Client du serveur Qdrant lancé par docker compose (démonstration)."""
    return QdrantClient(url=url)


# Clés enregistrées dans les métadonnées de la collection.
_MODEL_KEY = "embedding_model"
_DIMENSION_KEY = "embedding_dimension"

# Mode de recherche de `PassageStore.search`, consigné dans les résultats
# d'évaluation.
SEARCH_MODE = "exacte"

# Points lus par page de parcours de la collection : valeur de départ.
_SCROLL_PAGE_SIZE = 1000


@contextmanager
def _qdrant_reachable() -> Iterator[None]:
    """Traduit un Qdrant injoignable en message d'action en français."""
    try:
        yield
    except ResponseHandlingException:
        raise DependencyError(
            "Qdrant ne répond pas : lancez `docker compose up -d`, puis réessayez."
        ) from None


def _point_id(passage: Passage, rank: int) -> str:
    # Le condensat du texte fait changer l'identifiant quand le découpage change
    # (taille des Passages) : l'ingestion reconnaît ainsi un article déjà indexé
    # avec exactement ces Passages, et seulement celui-là.
    digest = hashlib.sha256(passage.text.encode("utf-8")).hexdigest()
    key = (
        f"{passage.page_id}/{passage.revision_id}/{passage.section_title}/{rank}/"
        f"{digest}"
    )
    return str(uuid.uuid5(_POINT_NAMESPACE, key))


def point_ids(passages: Sequence[Passage]) -> list[str]:
    """Identifiants des points de ces Passages, dans le même ordre.

    Ils dépendent de la Révision, de la section, du rang dans la section et du
    texte : réindexer les mêmes Passages réécrit les mêmes points.
    """
    ranks: dict[tuple[int, int, str], int] = {}
    ids: list[str] = []
    for passage in passages:
        section = (passage.page_id, passage.revision_id, passage.section_title)
        rank = ranks.get(section, 0)
        ranks[section] = rank + 1
        ids.append(_point_id(passage, rank))
    return ids


class PassageStore:
    def __init__(
        self, client: QdrantClient, collection: str, embedding_model: str
    ) -> None:
        self._client = client
        self._collection = collection
        self._embedding_model = embedding_model

    @_qdrant_reachable()
    def drop(self) -> None:
        """Supprime la collection (réindexation explicite)."""
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)

    @_qdrant_reachable()
    def check_model(self) -> None:
        """Refuse tout de suite un autre modèle, avant de calculer des embeddings."""
        if self._client.collection_exists(self._collection):
            self._check_compatible(None)

    def _check_compatible(self, dimension: int | None) -> None:
        """Refuse de mélanger deux modèles d'embeddings dans la collection.

        Sans `dimension`, seul le nom du modèle est comparé.
        """
        metadata = self._client.get_collection(self._collection).config.metadata or {}
        recorded_model = metadata.get(_MODEL_KEY)
        recorded_dimension = metadata.get(_DIMENSION_KEY)
        if recorded_model == self._embedding_model and (
            dimension is None or recorded_dimension == dimension
        ):
            return
        recorded = (
            "sans modèle d'embeddings enregistré"
            if recorded_model is None
            else f"avec le modèle d'embeddings « {recorded_model} » "
            f"(dimension {recorded_dimension})"
        )
        raise EmbeddingModelMismatchError(
            f"La collection « {self._collection} » a été indexée {recorded}, "
            f"mais le réglage actuel est « {self._embedding_model} »"
            f"{'' if dimension is None else f' (dimension {dimension})'}. Les vecteurs de deux modèles ne se "
            "comparent pas : réindexez explicitement le corpus (commande "
            "`python -m rag_provence indexer --reindexer`) ou revenez à l'ancien "
            "modèle."
        )

    @_qdrant_reachable()
    def upsert(
        self, passages: Sequence[Passage], vectors: Sequence[Sequence[float]]
    ) -> None:
        if not passages:
            return
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(
                    size=len(vectors[0]), distance=models.Distance.COSINE
                ),
                metadata={
                    _MODEL_KEY: self._embedding_model,
                    _DIMENSION_KEY: len(vectors[0]),
                },
            )
        else:
            self._check_compatible(len(vectors[0]))
        points: list[models.PointStruct] = []
        for passage, vector, point_id in zip(
            passages, vectors, point_ids(passages), strict=True
        ):
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=list(vector),
                    payload={
                        "article_title": passage.article_title,
                        "section_title": passage.section_title,
                        "page_id": passage.page_id,
                        "revision_id": passage.revision_id,
                        "text": passage.text,
                    },
                )
            )
        self._client.upsert(self._collection, points=points)

    @_qdrant_reachable()
    def indexed_point_ids(self) -> dict[int, set[str]]:
        """Identifiants des points déjà écrits, par identifiant de page."""
        indexed: dict[int, set[str]] = {}
        if not self._client.collection_exists(self._collection):
            return indexed
        offset: models.ExtendedPointId | None = None
        while True:
            points, offset = self._client.scroll(
                self._collection,
                limit=_SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=["page_id"],
                with_vectors=False,
            )
            for point in points:
                page_id = int((point.payload or {})["page_id"])
                indexed.setdefault(page_id, set()).add(str(point.id))
            if offset is None:
                return indexed

    @_qdrant_reachable()
    def delete_points(self, ids: Sequence[str]) -> None:
        if ids:
            self._client.delete(
                self._collection, points_selector=models.PointIdsList(points=list(ids))
            )

    @_qdrant_reachable()
    def search(self, vector: Sequence[float], limit: int) -> list[RetrievedPassage]:
        if not self._client.collection_exists(self._collection):
            return []
        self._check_compatible(len(vector))
        # Recherche exacte : le résultat de la recherche approximative
        # dépend de la construction de l'index, et elle a manqué sur un index
        # neuf le Passage le plus proche.
        response = self._client.query_points(
            self._collection,
            query=list(vector),
            limit=limit,
            with_payload=True,
            search_params=models.SearchParams(exact=True),
        )
        results: list[RetrievedPassage] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                RetrievedPassage(
                    passage=Passage(
                        article_title=str(payload["article_title"]),
                        section_title=str(payload["section_title"]),
                        page_id=int(payload["page_id"]),
                        revision_id=int(payload["revision_id"]),
                        text=str(payload["text"]),
                    ),
                    score=point.score,
                )
            )
        return results
