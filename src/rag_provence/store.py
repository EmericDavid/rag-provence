"""Magasin vectoriel des Passages, sur Qdrant."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from rag_provence.passages import Passage

# Espace de noms fixe : les identifiants de points sont dérivés du contenu, donc
# réindexer les mêmes Révisions réécrit les mêmes points.
_POINT_NAMESPACE = uuid.UUID("6f0d1c1e-3f57-4b1a-9a3e-2d6d7a5c9e10")


@dataclass(frozen=True)
class RetrievedPassage:
    passage: Passage
    score: float


def create_memory_client() -> QdrantClient:
    """Client Qdrant en mémoire (tests). Le mode serveur viendra avec les adaptateurs réels."""
    return QdrantClient(":memory:")


def _point_id(passage: Passage, rank: int) -> str:
    key = f"{passage.page_id}/{passage.revision_id}/{passage.section_title}/{rank}"
    return str(uuid.uuid5(_POINT_NAMESPACE, key))


class PassageStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self._client = client
        self._collection = collection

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
            )
        ranks: dict[tuple[int, int, str], int] = {}
        points: list[models.PointStruct] = []
        for passage, vector in zip(passages, vectors, strict=True):
            section = (passage.page_id, passage.revision_id, passage.section_title)
            rank = ranks.get(section, 0)
            ranks[section] = rank + 1
            points.append(
                models.PointStruct(
                    id=_point_id(passage, rank),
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

    def search(self, vector: Sequence[float], limit: int) -> list[RetrievedPassage]:
        if not self._client.collection_exists(self._collection):
            return []
        response = self._client.query_points(
            self._collection, query=list(vector), limit=limit, with_payload=True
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
