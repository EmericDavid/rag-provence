"""Interfaces étroites des modèles externes.

Les adaptateurs réels (par exemple Ollama) et les doublures de test
implémentent ces protocoles ; le pipeline ne connaît rien d'autre d'eux.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from rag_provence.passages import Passage


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embeddings des textes de Passages, dans le même ordre."""
        ...

    def embed_query(self, text: str, instruction: str | None = None) -> list[float]:
        """Embedding d'une question, avec l'instruction de requête de l'éditeur."""
        ...


class Generator(Protocol):
    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        """Rédige la réponse à partir des seuls Passages fournis.

        Le Passage de rang i (en partant de 0) porte le numéro i + 1 : la réponse
        doit le citer sous la forme [i + 1].
        """
        ...

    def stream(self, question: str, passages: Sequence[Passage]) -> Iterator[str]:
        """Même réponse que `generate`, livrée par fragments au fil de la génération.

        Les fragments mis bout à bout forment la réponse complète. Une dépendance
        indisponible lève `DependencyError`, avant ou pendant le flux.
        """
        ...


@dataclass(frozen=True)
class RankedPassage:
    """Passage candidat avec le score que lui donne le reranker (plus haut : plus pertinent)."""

    passage: Passage
    score: float


class Reranker(Protocol):
    def rerank(
        self, question: str, passages: Sequence[Passage]
    ) -> list[RankedPassage]:
        """Réordonne les candidats selon leur pertinence pour la question.

        Renvoie tous les candidats, du plus pertinent au moins pertinent, chacun avec
        son score. Le choix du modèle (cross-encodeur, variante Qwen3) reste caché
        derrière cette interface : le pipeline n'en connaît pas d'autre.
        """
        ...
