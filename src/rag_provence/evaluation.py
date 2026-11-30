"""Évaluation : hit@k et MRR de la recherche avec et sans reranking.

Lit le Jeu d'évaluation (seules les questions validées par l'auteur), exécute
la recherche, calcule les métriques avec les fonctions de `metrics` sur les
questions ayant un Article de référence, et consigne les Questions
sans réponse pour la relecture sans les compter.
"""

import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from rag_provence.config import Settings
from rag_provence.metrics import QuestionResult, hit_at_k, mean_reciprocal_rank
from rag_provence.passages import Passage
from rag_provence.pipeline import Rag
from rag_provence.reranker import hugging_face_cache_dir
from rag_provence.store import SEARCH_MODE

# Valeurs de k mesurées. Les k supérieurs au nombre de candidats sont omis.
HIT_KS = (1, 3, 5, 10, 20)
TIMEOUT_SECONDS = 5.0
UNKNOWN_VERSION = "inconnue"


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    text: str
    reference_page_ids: frozenset[int] | None


def load_evaluation_set(path: Path) -> list[EvalQuestion]:
    """Questions validées par l'auteur ; les autres sont ignorées."""
    data = json.loads(path.read_text(encoding="utf-8"))
    questions: list[EvalQuestion] = []
    for raw in data["questions"]:
        if raw.get("validee_par_auteur") is not True:
            continue
        references = frozenset(int(a["page_id"]) for a in raw["articles_reference"])
        questions.append(
            EvalQuestion(raw["id"], raw["question"], references or None)
        )
    if not questions:
        raise ValueError(f"aucune question validée dans {path}")
    return questions


def collect_model_versions(
    settings: Settings, transport: httpx.BaseTransport | None = None
) -> dict[str, dict[str, str | None]]:
    """Empreintes des modèles Ollama (`/api/tags`) et révision du reranker en cache."""
    url = settings.ollama_url.rstrip("/")
    try:
        with httpx.Client(transport=transport, timeout=TIMEOUT_SECONDS) as client:
            response = client.get(f"{url}/api/tags")
            response.raise_for_status()
            digests = {
                str(m["name"]): str(m["digest"])
                for m in response.json()["models"]
                if m.get("digest")
            }
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        digests = {}

    def digest(model: str) -> str:
        value = digests.get(model if ":" in model else f"{model}:latest")
        return _known(f"empreinte Ollama de {model}", value)

    return {
        "llm": {"nom": settings.llm_model, "digest": digest(settings.llm_model)},
        "embeddings": {
            "nom": settings.embedding_model,
            "digest": digest(settings.embedding_model),
        },
        "reranker": {
            "nom": settings.reranker_model,
            "revision": _known(
                f"version du reranker {settings.reranker_model}",
                _reranker_revision(settings.reranker_model),
            ),
        },
    }


def _known(label: str, value: str | None) -> str:
    """La valeur, ou « inconnue » avec un avertissement visible."""
    if value:
        return value
    print(
        f"Avertissement : {label} est {UNKNOWN_VERSION}, "
        "la mesure ne sera pas reproductible à l'identique.",
        file=sys.stderr,
    )
    return UNKNOWN_VERSION


def _reranker_revision(model: str) -> str | None:
    """Révision du reranker en cache, ou None si absente ou ambiguë."""
    snapshots = (
        hugging_face_cache_dir() / f"models--{model.replace('/', '--')}" / "snapshots"
    )
    if not snapshots.is_dir():
        return None
    names = sorted(p.name for p in snapshots.iterdir())
    return names[0] if len(names) == 1 else None


def _rank(passages: Sequence[Passage], references: frozenset[int]) -> int | None:
    return next(
        (
            rank
            for rank, passage in enumerate(passages, start=1)
            if passage.page_id in references
        ),
        None,
    )


def _metrics(results: list[QuestionResult], candidates: int) -> dict[str, float]:
    metrics = {
        f"hit@{k}": hit_at_k(results, k) for k in HIT_KS if k <= candidates
    }
    metrics["mrr"] = mean_reciprocal_rank(results)
    return metrics


def evaluate(
    rag: Rag,
    questions: Sequence[EvalQuestion],
    settings: Settings,
    versions: dict[str, dict[str, str | None]],
    source: str,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Exécute la mesure et renvoie le contenu du fichier de résultats."""
    started = clock()
    without: list[QuestionResult] = []
    with_reranking: list[QuestionResult] = []
    details: list[dict[str, Any]] = []
    unanswerable: list[dict[str, Any]] = []
    search_seconds = 0.0
    for question in questions:
        if question.reference_page_ids is None:
            continue
        references = question.reference_page_ids
        begun = clock()
        ranking = rag.rank_candidates(question.text)
        search_seconds += clock() - begun
        without.append(
            QuestionResult(tuple(p.page_id for p in ranking.vector), references)
        )
        with_reranking.append(
            QuestionResult(tuple(p.page_id for p in ranking.reranked), references)
        )
        details.append(
            {
                "id": question.id,
                "rang_sans_reranking": _rank(ranking.vector, references),
                "rang_avec_reranking": _rank(ranking.reranked, references),
            }
        )
    for question in questions:
        if question.reference_page_ids is not None:
            continue
        answer = rag.ask(question.text)
        unanswerable.append(
            {
                "id": question.id,
                "question": question.text,
                "refus": answer.refused,
                "reponse": answer.text,
                "sources": [
                    {"article": s.article_title, "section": s.section_title}
                    for s in answer.sources
                ],
            }
        )
    articles, passages = rag.corpus_size()
    candidates = settings.retrieval_candidates
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "jeu": {
            "fichier": source,
            "questions_validees": len(questions),
            "avec_reference": len(details),
            "sans_reponse": len(unanswerable),
        },
        "corpus": {"articles": articles, "passages": passages},
        "reglages": {"recherche": SEARCH_MODE}
        | {
            key: value
            for key, value in asdict(settings).items()
            if key
            in (
                "passage_max_chars",
                "passage_overlap_chars",
                "retrieval_candidates",
                "reranking_keep",
                "reranking_enabled",
                "reranker_device",
                "min_relevance_score",
                "llm_context_tokens",
                "llm_temperature",
                "llm_seed",
            )
        },
        "modeles": versions,
        "metriques": {
            "sans_reranking": _metrics(without, candidates),
            "avec_reranking": _metrics(with_reranking, candidates),
        },
        "questions": details,
        "sans_reponse": unanswerable,
        "duree_secondes": {
            "recherche_et_reranking": round(search_seconds, 1),
            "total": round(clock() - started, 1),
        },
    }


def format_table(result: dict[str, Any]) -> str:
    """Tableau lisible des métriques, avec et sans reranking."""
    without = result["metriques"]["sans_reranking"]
    with_reranking = result["metriques"]["avec_reranking"]
    lines = [f"{'métrique':<10}{'sans reranking':>16}{'avec reranking':>16}"]
    for key in without:
        label = "MRR" if key == "mrr" else key
        lines.append(
            f"{label:<10}{_fr(without[key]):>16}{_fr(with_reranking[key]):>16}"
        )
    jeu = result["jeu"]
    lines.append(
        f"{jeu['avec_reference']} questions mesurées, {jeu['sans_reponse']} sans "
        f"réponse (consignées, hors métriques)."
    )
    return "\n".join(lines)


def _fr(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")
