"""Reranker réel : cross-encodeur chargé dans le processus Python.

PyTorch et sentence-transformers sont importés à la construction de l'adaptateur,
jamais à l'import du module : les tests, la commande de vérification et le
pipeline sans reranking ne les chargent pas.
"""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rag_provence.config import Settings
from rag_provence.errors import DependencyError
from rag_provence.passages import Passage
from rag_provence.ports import RankedPassage, Reranker

# Taille de lot de la prédiction. Valeur de départ, non mesurée : 20 candidats
# de 1 500 caractères tiennent en deux lots.
DEFAULT_BATCH_SIZE = 16

# Fichiers reconnus dans le cache Hugging Face, un seul de chaque liste suffit. Un
# téléchargement interrompu ne laisse pas le fichier inachevé dans les instantanés.
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_TOKENIZER_FILES = (
    "tokenizer.json",
    "sentencepiece.bpe.model",
    "spiece.model",
    "tokenizer.model",
    "vocab.txt",
    "vocab.json",
)


class CrossEncoderReranker:
    """Score chaque couple (question, Passage) avec un CrossEncoder de sentence-transformers.

    Le texte du Passage est celui qui est indexé (titre de l'article et de la
    section en préfixe). Le score est celui du modèle (une probabilité entre 0 et 1
    pour bge-reranker-v2-m3) : il ne se compare qu'entre candidats d'une même question.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise DependencyError(
                f"RAG_RERANKER_DEVICE={device} demandé, mais cette installation de "
                "PyTorch n'a pas de CUDA : utilisez RAG_RERANKER_DEVICE=cpu."
            )
        self._batch_size = batch_size
        # Sans `local_files_only`, la bibliothèque contacte Hugging Face à chaque
        # chargement, même quand le modèle est en cache. Avec, elle charge sans erreur
        # un cache privé de tokenizer : l'option est réservée à un cache complet.
        self._model: Any = CrossEncoder(
            model_name, device=device, local_files_only=is_model_cached(model_name)
        )
        # Sans réseau, un cache privé de tokenizer se charge aussi : on s'arrête ici.
        snapshot = _main_snapshot(model_name)
        if snapshot is not None and not _has_one_of(snapshot, _TOKENIZER_FILES):
            raise DependencyError(
                f"Le cache Hugging Face de {model_name} n'a pas de tokenizer, le "
                f"classement serait faux : lancez `uv run hf download {model_name}`."
            )

    def rerank(
        self, question: str, passages: Sequence[Passage]
    ) -> list[RankedPassage]:
        if not passages:
            return []
        pairs = [(question, passage.indexed_text) for passage in passages]
        scores = self._model.predict(
            pairs, batch_size=self._batch_size, show_progress_bar=False
        )
        ranked = [
            RankedPassage(passage, float(score))
            for passage, score in zip(passages, scores, strict=True)
        ]
        # Tri stable : à score égal, l'ordre de la recherche est conservé.
        return sorted(ranked, key=lambda r: r.score, reverse=True)


def create_reranker(settings: Settings) -> Reranker:
    """Construit le reranker choisi par les réglages (`reranker_model`, `reranker_device`).

    Seuls les cross-encodeurs sont pris en charge. Une autre famille de modèles
    s'ajouterait ici par une branche sur le nom du modèle, sans toucher au pipeline.
    """
    return CrossEncoderReranker(settings.reranker_model, settings.reranker_device)


def hugging_face_cache_dir() -> Path:
    """Dossier du cache Hugging Face, selon les mêmes variables que la bibliothèque."""
    explicit = os.environ.get("HF_HUB_CACHE")
    if explicit:
        return Path(explicit)
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def is_model_cached(model_name: str) -> bool:
    """Vrai si le cache Hugging Face a tout ce que le chargement exige.

    Configuration, poids et tokenizer sont cherchés dans la révision que désigne
    `refs/main`, celle qu'un chargement sans réseau utilise. Ne charge ni PyTorch
    ni sentence-transformers, et ne touche pas au réseau.
    """
    snapshot = _main_snapshot(model_name)
    return snapshot is not None and all(
        _has_one_of(snapshot, names)
        for names in (("config.json",), _WEIGHT_FILES, _TOKENIZER_FILES)
    )


def _main_snapshot(model_name: str) -> Path | None:
    """Dossier de la révision `refs/main` du modèle dans le cache, ou None."""
    model_dir = hugging_face_cache_dir() / f"models--{model_name.replace('/', '--')}"
    try:
        revision = (model_dir / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return model_dir / "snapshots" / revision


def _has_one_of(folder: Path, names: tuple[str, ...]) -> bool:
    return any((folder / name).exists() for name in names)
