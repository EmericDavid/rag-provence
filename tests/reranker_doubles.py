"""Doublure déterministe du reranker (seam 1) et faux cache Hugging Face."""

from collections.abc import Sequence
from pathlib import Path

from rag_provence.passages import Passage
from rag_provence.ports import RankedPassage


def put_reranker_in_cache(cache: Path, model: str, without: str = "") -> None:
    """Écrit dans `cache` un modèle disposé comme par Hugging Face, `without` en moins."""
    model_dir = cache / f"models--{model.replace('/', '--')}"
    snapshot = model_dir / "snapshots" / "abc123"
    snapshot.mkdir(parents=True, exist_ok=True)
    (model_dir / "refs").mkdir(exist_ok=True)
    (model_dir / "refs" / "main").write_text("abc123")
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        if name != without:
            (snapshot / name).write_text("{}")


class ReversingReranker:
    """Reranker qui place en tête les candidats les moins bien classés par la recherche.

    Le dernier candidat reçu devient le premier ; le score décroît avec le rang.
    Les appels sont enregistrés : question et candidats, dans l'ordre reçu.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[Passage]]] = []

    def rerank(
        self, question: str, passages: Sequence[Passage]
    ) -> list[RankedPassage]:
        self.calls.append((question, list(passages)))
        ordered = list(reversed(passages))
        return [
            RankedPassage(passage, score=float(len(ordered) - rank))
            for rank, passage in enumerate(ordered)
        ]
