"""Doublures déterministes pour les tests : embeddings lexicaux et générateur."""

import hashlib
import math
import re
import unicodedata
from collections.abc import Iterator, Sequence

from rag_provence.errors import DependencyError
from rag_provence.passages import Passage

_STOPWORDS = frozenset(
    "le la les un une des du de d l au aux et ou en a est sont ce cet cette ces "
    "il elle ils elles on qui que quoi dont par pour sur sous dans avec sans "
    "se sa son ses leur leurs ne pas plus y n s qu c j m t".split()
)

EMBEDDING_DIMENSIONS = 512


def _tokens(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFD", text.lower())
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    words = re.findall(r"[a-z0-9]+", without_accents)
    return [word for word in words if word not in _STOPWORDS and len(word) > 1]


def _bucket(token: str) -> int:
    digest = hashlib.md5(token.encode("utf-8"), usedforsecurity=False).digest()
    return int.from_bytes(digest[:4], "big") % EMBEDDING_DIMENSIONS


def _embed(text: str) -> list[float]:
    vector = [0.0] * EMBEDDING_DIMENSIONS
    for token in _tokens(text):
        vector[_bucket(token)] += 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def _embed_all(texts: Sequence[str]) -> list[list[float]]:
    return [_embed(text) for text in texts]


class LexicalEmbedder:
    """Embeddings par hachage de mots : la similarité reflète les mots communs.

    L'instruction de requête est enregistrée mais n'influence pas le vecteur.
    """

    def __init__(self) -> None:
        self.query_instructions: list[str | None] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [_embed(text) for text in texts]

    def embed_query(self, text: str, instruction: str | None = None) -> list[float]:
        self.query_instructions.append(instruction)
        return _embed(text)


class ScriptedGenerator:
    """Générateur qui renvoie une réponse fixée et enregistre ses appels."""

    def __init__(self, reply: str = "Réponse de test [1].") -> None:
        self.reply = reply
        self.calls: list[tuple[str, list[Passage]]] = []

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        self.calls.append((question, list(passages)))
        return self.reply

    def stream(self, question: str, passages: Sequence[Passage]) -> Iterator[str]:
        """Même réponse que `generate`, livrée mot par mot."""
        self.calls.append((question, list(passages)))
        yield from re.findall(r"\S+\s*", self.reply)


class UnavailableEmbedder:
    """Ollama éteint après l'indexation : les questions lèvent une erreur de dépendance."""

    def __init__(self, message: str) -> None:
        self._message = message

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return _embed_all(texts)

    def embed_query(self, text: str, instruction: str | None = None) -> list[float]:
        raise DependencyError(self._message)


class UnavailableGenerator:
    """Génération indisponible : lève une erreur de dépendance (ou une erreur
    technique inattendue avec `unexpected`) avant tout fragment."""

    def __init__(self, message: str, unexpected: bool = False) -> None:
        self._message = message
        self._unexpected = unexpected
        self.calls: list[tuple[str, list[Passage]]] = []

    def _fail(self) -> Exception:
        if self._unexpected:
            return RuntimeError(self._message)
        return DependencyError(self._message)

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        raise self._fail()

    def stream(self, question: str, passages: Sequence[Passage]) -> Iterator[str]:
        raise self._fail()
        yield  # pragma: no cover
