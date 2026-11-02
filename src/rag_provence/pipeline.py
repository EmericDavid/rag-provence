"""Pipeline de réponse : ingestion, recherche vectorielle, génération."""

import re
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

from qdrant_client import QdrantClient

from rag_provence.articles import Article
from rag_provence.config import ENV_PREFIX, Settings
from rag_provence.ingestion import IngestionReport, ProgressCallback, ingest_articles
from rag_provence.passages import Passage
from rag_provence.ports import Embedder, Generator, Reranker
from rag_provence.sources import CitedSource, cite_sources
from rag_provence.store import PassageStore, create_memory_client

# Instruction de requête recommandée par l'éditeur du modèle d'embeddings,
# écrite en anglais comme dans sa documentation.
QUERY_INSTRUCTION = (
    "Given a question, retrieve Wikipedia passages that answer the question"
)


REFUSAL_MESSAGE = "Je ne trouve pas la réponse à cette question dans les sources."


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[CitedSource] = field(default_factory=list)
    refused: bool = False


@dataclass(frozen=True)
class Fragment:
    """Morceau de réponse reçu pendant la génération."""

    text: str


@dataclass(frozen=True)
class Completed:
    """Fin du flux : réponse nettoyée, Sources citées et indicateur de refus."""

    answer: Answer


StreamEvent = Fragment | Completed


@dataclass(frozen=True)
class CandidateRanking:
    """Les mêmes candidats classés par la recherche vectorielle, puis par le reranker."""

    vector: list[Passage]
    reranked: list[Passage]


class Rag:
    def __init__(
        self,
        embedder: Embedder,
        generator: Generator,
        settings: Settings,
        qdrant_client: QdrantClient | None = None,
        clock: Callable[[], float] = time.perf_counter,
        reranker: Reranker | None = None,
    ) -> None:
        if reranker is None and settings.reranking_enabled:
            raise ValueError(
                "le reranking est activé mais aucun reranker n'est fourni : "
                f"fournissez-en un ou désactivez-le ({ENV_PREFIX}RERANKING_ENABLED=false)"
            )
        self._reranker = reranker
        self._clock = clock
        self._embedder = embedder
        self._generator = generator
        self._settings = settings
        self._store = PassageStore(
            qdrant_client if qdrant_client is not None else create_memory_client(),
            settings.qdrant_collection,
            settings.embedding_model,
        )

    @property
    def settings(self) -> Settings:
        return self._settings

    def reindex(
        self, articles: Sequence[Article], progress: ProgressCallback | None = None
    ) -> IngestionReport:
        """Remplace l'index par celui du modèle d'embeddings courant."""
        self._store.drop()
        return self.ingest(articles, progress)

    def ingest(
        self, articles: Sequence[Article], progress: ProgressCallback | None = None
    ) -> IngestionReport:
        """Indexe les articles ; ne recalcule pas ceux qui sont déjà indexés."""
        return ingest_articles(
            articles,
            embedder=self._embedder,
            store=self._store,
            settings=self._settings,
            clock=self._clock,
            progress=progress,
        )

    def corpus_size(self) -> tuple[int, int]:
        """Nombre d'articles et de Passages actuellement indexés."""
        indexed = self._store.indexed_point_ids()
        return len(indexed), sum(len(ids) for ids in indexed.values())

    def rank_candidates(self, question: str) -> CandidateRanking:
        """Candidats de la recherche, dans l'ordre vectoriel puis dans celui du reranker.

        Sert à la mesure : les deux classements viennent d'une seule recherche.
        Le seuil de refus n'intervient pas (il ne concerne que la réponse).
        """
        if self._reranker is None:
            raise ValueError(
                "la mesure compare avec et sans reranking : il doit être activé "
                f"({ENV_PREFIX}RERANKING_ENABLED=true)"
            )
        query = self._embedder.embed_query(question, QUERY_INSTRUCTION)
        candidates = [
            r.passage
            for r in self._store.search(query, self._settings.retrieval_candidates)
        ]
        reranked = [r.passage for r in self._reranker.rerank(question, candidates)]
        return CandidateRanking(vector=candidates, reranked=reranked)

    def ask(self, question: str) -> Answer:
        return self.ask_with_passages(question)[0]

    def ask_with_passages(self, question: str) -> tuple[Answer, list[Passage]]:
        """Comme `ask`, avec les Passages fournis au générateur (vide en cas de refus
        par seuil). Sert à la relecture de fidélité."""
        kept = self._retrieve(question)
        if kept is None:
            return Answer(text=REFUSAL_MESSAGE, refused=True), []
        return _finish(self._generator.generate(question, kept), kept), kept

    def ask_stream(self, question: str) -> Iterator[StreamEvent]:
        """Comme `ask`, mais la réponse arrive par fragments, suivis d'un `Completed`.

        Les fragments sont le texte brut du modèle (marqueurs [n] compris) ; le
        `Completed` porte le texte nettoyé des numéros invalides et les seules
        Sources citées valides. Un refus par seuil n'envoie aucun fragment.
        """
        kept = self._retrieve(question)
        if kept is None:
            yield Completed(Answer(text=REFUSAL_MESSAGE, refused=True))
            return
        parts: list[str] = []
        for text in self._generator.stream(question, kept):
            parts.append(text)
            yield Fragment(text)
        yield Completed(_finish("".join(parts), kept))

    def _retrieve(self, question: str) -> list[Passage] | None:
        """Passages à fournir au générateur, ou None si la réponse est le refus."""
        query = self._embedder.embed_query(question, QUERY_INSTRUCTION)
        retrieved = self._store.search(query, self._settings.retrieval_candidates)
        threshold = self._settings.min_relevance_score
        if not retrieved or (
            threshold is not None and retrieved[0].score < threshold
        ):
            return None
        return self._select(question, [r.passage for r in retrieved])

    def _select(self, question: str, candidates: list[Passage]) -> list[Passage]:
        """Passages fournis au générateur, dans l'ordre qui fixe leur numérotation."""
        keep = self._settings.reranking_keep
        if self._reranker is None or not self._settings.reranking_enabled:
            return candidates[:keep]
        ranked = self._reranker.rerank(question, candidates)
        return [r.passage for r in ranked[:keep]]


_CITATION = re.compile(r"\[[\d,\s]*\]")


def _normalize(text: str) -> str:
    """Texte sans marqueurs [n], espaces en trop, casse ni ponctuation finale."""
    without_markers = _CITATION.sub(" ", text)
    return " ".join(without_markers.split()).rstrip(" .!?…").casefold()


def is_refusal(text: str) -> bool:
    """Vrai si la réponse est la phrase de refus, à la forme près.

    Tolère espaces, casse, ponctuation finale et numéros de citation autour de
    la phrase ; toute autre phrase en plus en fait une vraie réponse.
    """
    return _normalize(text) == _normalize(REFUSAL_MESSAGE)


def _finish(reply: str, passages: Sequence[Passage]) -> Answer:
    text, sources = cite_sources(reply, passages)
    # Le prompt demande au modèle de refuser avec exactement cette phrase.
    if is_refusal(text):
        return Answer(text=REFUSAL_MESSAGE, sources=[], refused=True)
    return Answer(text=text, sources=sources, refused=False)
