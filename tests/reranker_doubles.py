"""Doublure déterministe du reranker (seam 1)."""

from collections.abc import Sequence

from rag_provence.passages import Passage
from rag_provence.ports import RankedPassage


class ReversingReranker:
    """Reranker qui place en tête les candidats les moins bien classés par la recherche.

    Le dernier candidat reçu devient le premier ; le score décroît avec le rang.
    Les appels sont enregistrés : question et candidats, dans l'ordre reçu.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[Passage]]] = []

    def rerank(
        self, question: str, passages: Sequence[Passage]
    ) -> list[RankedPassage]:
        self.calls.append((question, list(passages)))
        ordered = list(reversed(passages))
        return [
            RankedPassage(passage, score=float(len(ordered) - rank))
            for rank, passage in enumerate(ordered)
        ]
