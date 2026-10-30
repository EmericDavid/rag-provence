"""Pipeline de réponse : ingestion, recherche vectorielle, génération."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from qdrant_client import QdrantClient

from rag_provence.articles import Article
from rag_provence.config import Settings
from rag_provence.passages import split_article
from rag_provence.ports import Embedder, Generator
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


class Rag:
    def __init__(
        self,
        embedder: Embedder,
        generator: Generator,
        settings: Settings,
        qdrant_client: QdrantClient | None = None,
    ) -> None:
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

    def reindex(self, articles: Sequence[Article]) -> None:
        """Remplace l'index par celui du modèle d'embeddings courant."""
        self._store.drop()
        self.ingest(articles)

    def ingest(self, articles: Sequence[Article]) -> None:
        settings = self._settings
        self._store.check_model()
        passages = [
            passage
            for article in articles
            for passage in split_article(
                article, settings.passage_max_chars, settings.passage_overlap_chars
            )
        ]
        vectors = self._embedder.embed_documents([p.indexed_text for p in passages])
        self._store.upsert(passages, vectors)

    def ask(self, question: str) -> Answer:
        query = self._embedder.embed_query(question, QUERY_INSTRUCTION)
        retrieved = self._store.search(query, self._settings.retrieval_candidates)
        threshold = self._settings.min_relevance_score
        if not retrieved or (
            threshold is not None and retrieved[0].score < threshold
        ):
            return Answer(text=REFUSAL_MESSAGE, refused=True)
        kept = [r.passage for r in retrieved[: self._settings.reranking_keep]]
        reply = self._generator.generate(question, kept)
        text, sources = cite_sources(reply, kept)
        return Answer(text=text, sources=sources)
