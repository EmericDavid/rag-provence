"""État des dépendances : Ollama, modèles présents, Qdrant et collection.

Le même contrôle sert la route de santé de l'API et la commande de vérification.
Chaque message est écrit en français et, quand quelque chose manque, dit quoi
faire.
"""

from dataclasses import dataclass
from typing import Any

import httpx

from rag_provence.config import Settings
from rag_provence.reranker import is_model_cached

# Valeur de départ, non mesurée : un contrôle de santé doit répondre vite.
TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class DependencyStatus:
    name: str
    ok: bool
    message: str


@dataclass(frozen=True)
class HealthReport:
    dependencies: tuple[DependencyStatus, ...]

    @property
    def ok(self) -> bool:
        return all(dependency.ok for dependency in self.dependencies)


def _with_default_tag(model: str) -> str:
    return model if ":" in model else f"{model}:latest"


class HealthChecker:
    def __init__(
        self, settings: Settings, transport: httpx.BaseTransport | None = None
    ) -> None:
        self._settings = settings
        self._client = httpx.Client(transport=transport, timeout=TIMEOUT_SECONDS)

    def check(self) -> HealthReport:
        settings = self._settings
        ollama, installed = self._check_ollama()
        models = [
            self._check_model(model, installed)
            for model in (settings.llm_model, settings.embedding_model)
        ]
        qdrant, collection = self._check_qdrant()
        reranker = self._check_reranker()
        return HealthReport((ollama, *models, qdrant, collection, reranker))

    def _check_reranker(self) -> DependencyStatus:
        """Reranker : modèle dans le cache Hugging Face ou à télécharger.

        Ne charge pas PyTorch : le périphérique est celui du réglage, pas un test de
        disponibilité de CUDA (fait à la construction du reranker).
        """
        settings = self._settings
        model = settings.reranker_model
        name = f"Reranker {model}"
        if not settings.reranking_enabled:
            return DependencyStatus(
                name, True, "reranking désactivé (RAG_RERANKING_ENABLED=false)."
            )
        if is_model_cached(model):
            return DependencyStatus(
                name,
                True,
                f"modèle présent dans le cache Hugging Face, "
                f"périphérique {settings.reranker_device}.",
            )
        return DependencyStatus(
            name,
            False,
            f"modèle à télécharger depuis Hugging Face (environ 2 Go) : il le sera au "
            f"premier usage, ou maintenant avec `uv run hf download {model}` "
            f"(périphérique prévu : {settings.reranker_device}).",
        )

    def _check_ollama(self) -> tuple[DependencyStatus, set[str] | None]:
        url = self._settings.ollama_url.rstrip("/")
        try:
            response = self._client.get(f"{url}/api/tags")
            response.raise_for_status()
            names = {
                _with_default_tag(str(model["name"]))
                for model in response.json().get("models", [])
            }
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return (
                DependencyStatus(
                    "Ollama",
                    False,
                    f"Ollama ne répond pas à {url} : démarrez Ollama "
                    "(application Ollama ou commande `ollama serve`).",
                ),
                None,
            )
        return DependencyStatus("Ollama", True, f"Ollama répond à {url}."), names

    def _check_model(self, model: str, installed: set[str] | None) -> DependencyStatus:
        name = f"Modèle {model}"
        if installed is None:
            return DependencyStatus(
                name, False, "non vérifié : Ollama ne répond pas."
            )
        if _with_default_tag(model) in installed:
            return DependencyStatus(name, True, "modèle présent.")
        return DependencyStatus(
            name, False, f"modèle absent : lancez `ollama pull {model}`."
        )

    def _check_qdrant(self) -> tuple[DependencyStatus, DependencyStatus]:
        settings = self._settings
        url = settings.qdrant_url.rstrip("/")
        collection_name = f"Collection {settings.qdrant_collection}"
        try:
            self._client.get(f"{url}/collections").raise_for_status()
        except httpx.HTTPError:
            return (
                DependencyStatus(
                    "Qdrant",
                    False,
                    f"Qdrant ne répond pas à {url} : lancez `docker compose up -d`.",
                ),
                DependencyStatus(
                    collection_name, False, "non vérifiée : Qdrant ne répond pas."
                ),
            )
        return (
            DependencyStatus("Qdrant", True, f"Qdrant répond à {url}."),
            self._check_collection(url, collection_name),
        )

    def _check_collection(self, url: str, name: str) -> DependencyStatus:
        settings = self._settings
        try:
            response = self._client.get(f"{url}/collections/{settings.qdrant_collection}")
            if response.status_code == 404:
                return DependencyStatus(
                    name,
                    False,
                    "collection absente : lancez `python -m rag_provence indexer "
                    "--manifeste corpus/manifeste.json` pour indexer les textes de data/.",
                )
            response.raise_for_status()
            result: dict[str, Any] = response.json()["result"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return DependencyStatus(name, False, "réponse de Qdrant illisible.")
        recorded = (result.get("config", {}).get("metadata") or {}).get(
            "embedding_model"
        )
        if recorded != settings.embedding_model:
            was = "sans modèle d'embeddings enregistré" if recorded is None else (
                f"avec le modèle d'embeddings « {recorded} »"
            )
            return DependencyStatus(
                name,
                False,
                f"collection indexée {was}, mais le réglage actuel est "
                f"« {settings.embedding_model} » : réindexez avec "
                "`python -m rag_provence indexer --reindexer`.",
            )
        return DependencyStatus(
            name,
            True,
            f"{result.get('points_count', 0)} passages indexés "
            f"avec « {settings.embedding_model} ».",
        )
