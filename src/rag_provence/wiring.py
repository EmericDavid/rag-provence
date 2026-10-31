"""Assemblage de la démonstration : Ollama pour les modèles, Qdrant en serveur."""

from rag_provence.config import Settings
from rag_provence.ollama import OllamaEmbedder, OllamaGenerator
from rag_provence.pipeline import Rag
from rag_provence.ports import Reranker
from rag_provence.reranker import create_reranker
from rag_provence.store import create_server_client


def build_rag(settings: Settings) -> Rag:
    """Pipeline branché sur les vrais services, selon les réglages.

    Le reranker (PyTorch, modèle chargé en mémoire) n'est construit que si le
    reranking est activé.
    """
    reranker: Reranker | None = (
        create_reranker(settings) if settings.reranking_enabled else None
    )
    return Rag(
        embedder=OllamaEmbedder(
            settings.ollama_url,
            settings.embedding_model,
            batch_size=settings.embedding_batch_size,
        ),
        generator=OllamaGenerator(
            settings.ollama_url,
            settings.llm_model,
            context_tokens=settings.llm_context_tokens,
            temperature=settings.llm_temperature,
            seed=settings.llm_seed,
        ),
        settings=settings,
        qdrant_client=create_server_client(settings.qdrant_url),
        reranker=reranker,
    )
