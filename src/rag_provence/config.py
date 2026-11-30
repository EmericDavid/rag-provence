"""Réglages centraux du projet.

Chaque réglage a une valeur par défaut et peut être remplacé par une variable
d'environnement nommée RAG_ suivie du nom du réglage en majuscules
(par exemple RAG_EMBEDDING_MODEL). Le type de la variable se déduit du type du
champ de Settings.
"""

import os
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from typing import Any, Literal, get_args, get_origin, get_type_hints

ENV_PREFIX = "RAG_"

RerankerDevice = Literal["cpu", "cuda"]


@dataclass(frozen=True)
class Settings:
    # Modèles.
    llm_model: str = "ministral-3:8b"
    embedding_model: str = "qwen3-embedding:0.6b"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: RerankerDevice = "cpu"
    reranking_enabled: bool = True

    # Contexte du LLM : Ollama utilise 4096 jetons par défaut sous 24 Go de VRAM,
    # donc fixé ici. 8192 correspond au contexte de 8K retenu pour les estimations
    # de VRAM : valeur de départ, à confirmer avec `ollama ps`.
    llm_context_tokens: int = 8192

    # Génération déterministe pour les évaluations : température 0 et graine
    # fixe (la valeur de la graine est arbitraire).
    llm_temperature: float = 0.0
    llm_seed: int = 42

    # Taille des passages en caractères. Valeurs de départ, à régler avec
    # l'évaluation, pas des résultats mesurés.
    passage_max_chars: int = 1500
    passage_overlap_chars: int = 200

    # Nombre de Passages visé par lot d'embeddings à l'ingestion (un article n'est
    # jamais réparti sur deux lots). Valeur de départ, à confirmer par une mesure
    # à petite échelle.
    embedding_batch_size: int = 32

    # Nombre de candidats récupérés puis gardés après reranking. Valeurs de
    # départ, à régler avec l'évaluation.
    retrieval_candidates: int = 20
    reranking_keep: int = 5

    # Seuil sous lequel aucun passage n'est jugé pertinent et l'assistant refuse.
    # Non calibré : aucune valeur n'est fixée avant l'évaluation. None signifie
    # qu'aucun refus par seuil n'est appliqué.
    min_relevance_score: float | None = None

    # Contact (adresse e-mail ou URL) inscrit dans le User-Agent des requêtes à
    # l'API MediaWiki, comme l'exige la politique d'usage de Wikimedia.
    # Jamais écrit dans le dépôt : à fournir par RAG_WIKIMEDIA_CONTACT.
    wikimedia_contact: str = ""

    # Services locaux, joints par l'adresse de boucle IPv4. Ils n'écoutent que sur
    # celle-ci, et sous Windows « localhost » essaie d'abord ::1 : chaque nouvelle
    # connexion attendait environ 2 s avant de passer à 127.0.0.1.
    ollama_url: str = "http://127.0.0.1:11434"
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "passages"

    def __post_init__(self) -> None:
        if not 0 <= self.passage_overlap_chars < self.passage_max_chars:
            raise ValueError(
                f"{ENV_PREFIX}PASSAGE_OVERLAP_CHARS : le chevauchement doit être "
                f"inférieur à la taille maximale des passages "
                f"({ENV_PREFIX}PASSAGE_MAX_CHARS)"
            )
        if self.embedding_batch_size < 1:
            raise ValueError(
                f"{ENV_PREFIX}EMBEDDING_BATCH_SIZE : le lot doit contenir au moins "
                "un Passage"
            )
        if not 1 <= self.reranking_keep <= self.retrieval_candidates:
            raise ValueError(
                f"{ENV_PREFIX}RERANKING_KEEP : le nombre de passages gardés doit "
                f"être compris entre 1 et le nombre de candidats récupérés "
                f"({ENV_PREFIX}RETRIEVAL_CANDIDATES)"
            )


def _parse_bool(raw: str) -> bool:
    value = raw.strip().lower()
    if value in ("true", "1"):
        return True
    if value in ("false", "0"):
        return False
    raise ValueError("attendu true, false, 1 ou 0")


def _parse_int(raw: str) -> int:
    try:
        return int(raw)
    except ValueError:
        raise ValueError("attendu un entier") from None


def _parse_float(raw: str) -> float:
    try:
        return float(raw)
    except ValueError:
        raise ValueError("attendu un nombre") from None


def _parse_choice(raw: str, choices: tuple[Any, ...]) -> str:
    value = raw.strip().lower()
    if value not in choices:
        listed = ", ".join(choices[:-1]) + " ou " + choices[-1]
        raise ValueError(f"attendu {listed}")
    return value


def _parser_for(annotation: object) -> Callable[[str], Any]:
    if annotation is bool:
        return _parse_bool
    if annotation is int:
        return _parse_int
    if annotation is float:
        return _parse_float
    if annotation is str:
        return str
    if get_origin(annotation) is Literal:
        choices = get_args(annotation)
        return lambda raw: _parse_choice(raw, choices)
    if get_origin(annotation) is types.UnionType and float in get_args(annotation):
        return _parse_float
    raise TypeError(f"type de réglage non pris en charge : {annotation!r}")


_PARSERS = {name: _parser_for(hint) for name, hint in get_type_hints(Settings).items()}


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Construit les réglages à partir des valeurs par défaut et de l'environnement.

    Une valeur invalide lève une ValueError qui nomme la variable concernée.
    """
    source = os.environ if environ is None else environ
    overrides: dict[str, Any] = {}
    for field in fields(Settings):
        variable = ENV_PREFIX + field.name.upper()
        if variable not in source:
            continue
        try:
            overrides[field.name] = _PARSERS[field.name](source[variable])
        except ValueError as error:
            raise ValueError(f"{variable} : {error}") from None
    return replace(Settings(), **overrides)
