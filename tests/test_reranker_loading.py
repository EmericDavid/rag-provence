"""Chargement du reranker : le réseau n'est sollicité que si le cache est incomplet.

sentence-transformers et PyTorch sont remplacés par des doublures : aucun modèle
n'est chargé ni téléchargé. La doublure reprend deux comportements observés avec
la bibliothèque : sans `local_files_only`, elle contacte Hugging Face même quand
le modèle est en cache ; elle charge un cache sans tokenizer sans signaler d'erreur
(le classement serait alors faux).
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from rag_provence.config import Settings
from rag_provence.errors import DependencyError
from rag_provence.reranker import create_reranker
from reranker_doubles import put_reranker_in_cache

MODEL = Settings().reranker_model


@dataclass
class FakeHub:
    """Modèles demandés à Hugging Face ; `reachable` dit si les fichiers arrivent."""

    reachable: bool = True
    asked: list[str] = field(default_factory=list)


@pytest.fixture
def hub(cache: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    """Installe les doublures des bibliothèques."""
    fake = FakeHub()

    class FakeCrossEncoder:
        def __init__(
            self, model_name: str, device: str, local_files_only: bool = False
        ) -> None:
            if local_files_only:
                return
            fake.asked.append(model_name)
            if fake.reachable:
                put_reranker_in_cache(cache, model_name)

    sentence_transformers = ModuleType("sentence_transformers")
    setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)
    torch = ModuleType("torch")
    setattr(torch, "cuda", SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return fake


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Cache Hugging Face vide, propre au test."""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    return tmp_path


def test_un_reranker_deja_telecharge_se_charge_sans_contacter_hugging_face(
    cache: Path, hub: FakeHub
) -> None:
    put_reranker_in_cache(cache, MODEL)

    create_reranker(Settings())

    assert hub.asked == []


def test_un_reranker_absent_est_demande_a_hugging_face(hub: FakeHub) -> None:
    create_reranker(Settings())

    assert hub.asked == [MODEL]


@pytest.mark.parametrize(
    "missing", ["config.json", "model.safetensors", "tokenizer.json"]
)
def test_un_cache_incomplet_est_complete_depuis_hugging_face(
    cache: Path, hub: FakeHub, missing: str
) -> None:
    put_reranker_in_cache(cache, MODEL, without=missing)

    create_reranker(Settings())

    assert hub.asked == [MODEL]


def test_un_tokenizer_introuvable_arrete_le_chargement_avec_la_commande_a_lancer(
    cache: Path, hub: FakeHub
) -> None:
    put_reranker_in_cache(cache, MODEL, without="tokenizer.json")
    hub.reachable = False

    with pytest.raises(DependencyError, match=f"uv run hf download {MODEL}"):
        create_reranker(Settings())
