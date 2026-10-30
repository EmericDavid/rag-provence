"""Adaptateur réel vers l'API MediaWiki de Wikipédia FR, avec httpx.

Respecte la politique d'usage de Wikimedia : requêtes envoyées en série (un seul
client synchrone, une pause entre deux requêtes), User-Agent descriptif avec un
contact, paramètre `maxlag`, attente quand l'API demande de ralentir.
"""

import time
from collections.abc import Callable, Mapping
from importlib import metadata
from typing import Any

import httpx

from .mediawiki import MediaWikiError

API_URL = "https://fr.wikipedia.org/w/api.php"
CONTACT_VARIABLE = "RAG_WIKIMEDIA_CONTACT"

# Valeurs de départ, non mesurées : à ajuster si l'API répond par des demandes de
# ralentissement.
DEFAULT_PAUSE_SECONDS = 0.2
MAX_LAG_SECONDS = "5"
MAX_ATTEMPTS = 5
TIMEOUT_SECONDS = 30.0
DEFAULT_RETRY_DELAY_SECONDS = 5.0


class ContactMissingError(RuntimeError):
    """Le contact à inscrire dans le User-Agent n'est pas renseigné."""


def _project_version() -> str:
    try:
        return metadata.version("rag-provence")
    except metadata.PackageNotFoundError:
        return "0"


def build_user_agent(contact: str) -> str:
    """User-Agent au format recommandé : client/version (contact) bibliothèque/version."""
    return (
        f"rag-provence/{_project_version()} "
        f"(demonstration RAG locale sur Wikipedia FR; {contact}) "
        f"httpx/{httpx.__version__}"
    )


class HttpMediaWikiApi:
    """Implémente `MediaWikiApi` par des requêtes GET en série."""

    def __init__(
        self,
        contact: str,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        pause_seconds: float = DEFAULT_PAUSE_SECONDS,
        url: str = API_URL,
    ) -> None:
        contact = contact.strip()
        if not contact:
            raise ContactMissingError(
                f"Contact Wikimedia manquant : renseignez {CONTACT_VARIABLE} "
                "(adresse e-mail ou URL). Il est inscrit dans le User-Agent des "
                "requêtes, comme l'exige la politique d'usage de Wikimedia, et ne "
                "doit jamais être écrit dans le dépôt."
            )
        self._client = httpx.Client(
            headers={"User-Agent": build_user_agent(contact)},
            transport=transport,
            timeout=TIMEOUT_SECONDS,
        )
        self._sleep = sleep
        self._pause_seconds = pause_seconds
        self._url = url
        self._requests_sent = 0

    def get(self, params: Mapping[str, str]) -> dict[str, Any]:
        if self._requests_sent and self._pause_seconds > 0:
            self._sleep(self._pause_seconds)
        self._requests_sent += 1
        for attempt in range(1, MAX_ATTEMPTS + 1):
            outcome = self._attempt(params)
            if isinstance(outcome, dict):
                return outcome
            if attempt < MAX_ATTEMPTS:
                self._sleep(outcome)
        raise MediaWikiError(
            f"l'API demande toujours de ralentir après {MAX_ATTEMPTS} essais"
        )

    def _attempt(self, params: Mapping[str, str]) -> dict[str, Any] | float:
        """Envoie une requête : la réponse décodée, ou le délai avant de la refaire."""
        try:
            response = self._client.get(
                self._url, params={**params, "maxlag": MAX_LAG_SECONDS}
            )
        except httpx.TransportError as error:
            raise MediaWikiError(f"échec de la connexion à l'API : {error}") from None
        if response.status_code in (429, 503):
            return _retry_delay(response)
        if response.status_code != 200:
            raise MediaWikiError(f"l'API a répondu HTTP {response.status_code}")
        try:
            body: dict[str, Any] = response.json()
        except ValueError:
            raise MediaWikiError("la réponse de l'API n'est pas du JSON") from None
        error_block = body.get("error")
        if error_block:
            if error_block.get("code") == "maxlag":
                return _retry_delay(response)
            raise MediaWikiError(
                f"{error_block.get('code')} : {error_block.get('info')}"
            )
        return body


def _retry_delay(response: httpx.Response) -> float:
    header = response.headers.get("Retry-After", "")
    try:
        return float(header)
    except ValueError:
        return DEFAULT_RETRY_DELAY_SECONDS
