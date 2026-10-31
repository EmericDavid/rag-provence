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

# Fichiers de poids reconnus dans le cache Hugging Face. Un téléchargement
# interrompu ne laisse pas de fichier de poids dans le dossier des instantanés.
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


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
        self._model: Any = CrossEncoder(model_name, device=device)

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

    Point d'extension : une autre famille de modèles (Qwen3-Reranker)
    s'ajoute ici par une branche sur le nom du modèle, sans toucher au pipeline.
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
    """Vrai si les poids du modèle sont déjà dans le cache Hugging Face.

    Ne charge ni PyTorch ni sentence-transformers, et ne touche pas au réseau.
    """
    snapshots = hugging_face_cache_dir() / f"models--{model_name.replace('/', '--')}" / "snapshots"
    if not snapshots.is_dir():
        return False
    return any(
        (snapshot / weights).exists()
        for snapshot in snapshots.iterdir()
        for weights in _WEIGHT_FILES
    )
