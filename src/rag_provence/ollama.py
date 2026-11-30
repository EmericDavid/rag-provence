"""Adaptateurs Ollama : embeddings et génération.

Ils implémentent les protocoles de `ports` avec des requêtes HTTP vers l'API
d'Ollama (httpx). Les tests injectent un transport simulé.
"""

import json
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import httpx

from rag_provence.errors import DependencyError
from rag_provence.passages import Passage
from rag_provence.prompt import SYSTEM_PROMPT, user_message

logger = logging.getLogger(__name__)

# Valeur de départ, non mesurée : le premier appel charge le modèle en VRAM, ce
# qui peut prendre plusieurs secondes.
TIMEOUT_SECONDS = 300.0

# Nombre de textes par requête d'embeddings. Valeur de départ, non mesurée.
DEFAULT_BATCH_SIZE = 32

# Attentes, en secondes, avant de redemander les embeddings d'un lot de Passages.
# Pendant une ingestion, Ollama ouvre et ferme de nombreuses connexions vers son
# processus d'inférence, car il en désactive la réutilisation ; Windows peut alors
# refuser par intermittence d'en ouvrir une, le port choisi venant d'être utilisé
# (événement TCP/IP 4227). Défaut signalé, non corrigé au 2026-11-30 :
# https://github.com/ollama/ollama/issues/18392
# Leur somme (127 s) dépasse les 120 s pendant lesquelles Windows a retenu une
# connexion fermée sur la machine de l'auteur (mesure du 2026-11-30).
RETRY_DELAYS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)

# Présent dans l'erreur renvoyée par Ollama quand il n'a pas pu ouvrir une
# connexion vers son processus d'inférence (message produit par Go).
_RUNNER_UNREACHABLE_MARKER = "dial tcp"


class OllamaRunnerUnreachableError(DependencyError):
    """Ollama n'a pas pu joindre son processus d'inférence : erreur passagère."""


class OllamaHttp:
    """Client HTTP minimal d'Ollama, qui traduit les échecs en messages d'action."""

    def __init__(
        self,
        base_url: str,
        transport: httpx.BaseTransport | None = None,
        timeout: float = TIMEOUT_SECONDS,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self._base_url, transport=transport, timeout=timeout
        )

    def post(self, path: str, body: dict[str, Any], model: str) -> dict[str, Any]:
        try:
            response = self._client.post(path, json=body)
        except httpx.TransportError:
            raise self._unreachable() from None
        self._check_status(response, model)
        try:
            decoded: dict[str, Any] = response.json()
        except ValueError:
            raise DependencyError("la réponse d'Ollama n'est pas du JSON.") from None
        return decoded

    def stream_post(
        self, path: str, body: dict[str, Any], model: str
    ) -> Iterator[dict[str, Any]]:
        """Lignes JSON d'une réponse en flux, au fur et à mesure de leur arrivée."""
        try:
            with self._client.stream("POST", path, json=body) as response:
                if response.status_code != 200:
                    response.read()
                self._check_status(response, model)
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        decoded: dict[str, Any] = json.loads(line)
                    except ValueError:
                        raise DependencyError(
                            "la réponse d'Ollama n'est pas du JSON."
                        ) from None
                    yield decoded
        except httpx.TransportError:
            raise self._unreachable() from None

    def _unreachable(self) -> DependencyError:
        return DependencyError(
            f"Ollama ne répond pas à {self._base_url} : démarrez Ollama "
            "(application Ollama ou commande `ollama serve`), puis réessayez."
        )

    @staticmethod
    def _check_status(response: httpx.Response, model: str) -> None:
        if response.status_code == 404:
            raise DependencyError(
                f"modèle absent : lancez `ollama pull {model}`, puis réessayez."
            )
        if response.status_code != 200:
            text = _error_text(response)
            error = (
                OllamaRunnerUnreachableError
                if _RUNNER_UNREACHABLE_MARKER in text
                else DependencyError
            )
            raise error(f"Ollama a répondu HTTP {response.status_code} : {text}")


def _error_text(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", response.text))
    except (ValueError, AttributeError):
        return response.text


class OllamaEmbedder:
    """Embeddings par l'endpoint `/api/embed` d'Ollama, en lots.

    `qwen3-embedding` attend un préfixe d'instruction pour les requêtes, au format
    « Instruct: {tâche}\\nQuery:{question} » (model card Hugging Face
    Qwen/Qwen3-Embedding-0.6B, fonction `get_detailed_instruct`), et rien de
    spécial pour les documents (« No need to add instruction for retrieval
    documents »). Le format est celui de la model card, y compris l'absence
    d'espace après « Query: ».
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        transport: httpx.BaseTransport | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = OllamaHttp(base_url, transport)
        self._model = model
        self._batch_size = batch_size
        self._sleep = sleep

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            vectors.extend(self._embed_with_retries(batch))
        return vectors

    def _embed_with_retries(self, texts: list[str]) -> list[list[float]]:
        """Redemande un lot quand Ollama n'a pas joint son processus d'inférence.

        Pour l'ingestion seulement : une question (`embed_query`) signale l'erreur
        tout de suite, comme toute autre erreur."""
        for attempt, delay in enumerate(RETRY_DELAYS, start=1):
            try:
                return self._embed(texts)
            except OllamaRunnerUnreachableError as error:
                logger.warning(
                    "Nouvelle tentative %d sur %d dans %.0f s, après l'erreur : %s",
                    attempt,
                    len(RETRY_DELAYS),
                    delay,
                    error,
                )
                self._sleep(delay)
        return self._embed(texts)

    def embed_query(self, text: str, instruction: str | None = None) -> list[float]:
        if instruction is not None:
            text = f"Instruct: {instruction}\nQuery:{text}"
        return self._embed([text])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        body = self._http.post(
            "/api/embed", {"model": self._model, "input": texts}, self._model
        )
        vectors: list[list[float]] = body.get("embeddings", [])
        if len(vectors) != len(texts):
            raise DependencyError(
                f"Ollama a renvoyé {len(vectors)} vecteurs pour {len(texts)} textes."
            )
        return vectors


class OllamaGenerator:
    """Génération par l'endpoint `/api/chat` d'Ollama, avec ou sans flux.

    Le contexte (`num_ctx`) est toujours envoyé : sans lui, Ollama applique son
    défaut de 4096 jetons sous 24 Go de VRAM et tronque en silence.
    `think: false` désactive le mode réflexion des modèles qui en ont un ;
    Ollama l'accepte aussi pour `ministral-3:8b`, qui ne raisonne pas.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        context_tokens: int,
        temperature: float,
        seed: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = OllamaHttp(base_url, transport)
        self._model = model
        self._options: dict[str, Any] = {
            "num_ctx": context_tokens,
            "temperature": temperature,
            "seed": seed,
        }

    def _chat_body(
        self, question: str, passages: Sequence[Passage], stream: bool
    ) -> dict[str, Any]:
        return {
            "model": self._model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message(question, passages)},
            ],
            "stream": stream,
            "think": False,
            "options": self._options,
        }

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        body = self._http.post(
            "/api/chat", self._chat_body(question, passages, False), self._model
        )
        try:
            return str(body["message"]["content"])
        except (KeyError, TypeError):
            raise DependencyError(
                "la réponse d'Ollama ne contient pas de message."
            ) from None

    def stream(self, question: str, passages: Sequence[Passage]) -> Iterator[str]:
        lines = self._http.stream_post(
            "/api/chat", self._chat_body(question, passages, True), self._model
        )
        for line in lines:
            if "error" in line:
                raise DependencyError(f"Ollama a signalé une erreur : {line['error']}")
            try:
                text = str(line["message"]["content"])
            except (KeyError, TypeError):
                raise DependencyError(
                    "la réponse d'Ollama ne contient pas de message."
                ) from None
            if text:
                yield text
