"""Commandes de la démonstration.

    python -m rag_provence verifier              # état d'Ollama, des modèles et de Qdrant
    python -m rag_provence indexer [--manifeste M] [--reindexer]
                                                 # indexe les articles téléchargés dans Qdrant
                                                 # (relançable : rien n'est recalculé si déjà indexé)
    python -m rag_provence demander "question"   # pose une question, affiche les Sources citées
    python -m rag_provence servir                # lance l'API web
    python -m rag_provence evaluer [--questions Q] [--sortie S]
                                                 # hit@k et MRR avec et sans reranking
    python -m rag_provence preparer-relecture [--questions Q] [--sortie S] [--graine G] [--taille N]
                                                 # fichier de relecture de fidélité
    python -m rag_provence compter-relecture FICHIER
                                                 # comptes bruts des verdicts saisis
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx

from rag_provence.config import Settings, load_settings
from rag_provence.corpus.manifest import load_manifest
from rag_provence.corpus.storage import load_articles
from rag_provence.errors import DependencyError
from rag_provence.evaluation import (
    collect_model_versions,
    evaluate,
    format_table,
    load_evaluation_set,
)
from rag_provence.fidelity import (
    DEFAULT_DRAW_SEED,
    SAMPLE_SIZE,
    build_review,
    count_verdicts,
    format_counts,
    has_verdicts,
)
from rag_provence.health import HealthChecker
from rag_provence.ingestion import (
    IngestionProgress,
    IngestionReport,
    ManifestSelection,
    select_by_manifest,
)
from rag_provence.pipeline import Rag

DEFAULT_DATA_DIR = Path("data")
DEFAULT_QUESTIONS = Path("eval") / "questions-candidates.json"
DEFAULT_RESULTS_DIR = Path("eval") / "results"
DEFAULT_REVIEW = Path("eval") / "relecture-fidelite.md"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
# Nombre maximal de titres listés dans un avertissement.
MAX_TITLES_SHOWN = 20


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    transport: httpx.BaseTransport | None = None,
    rag: Rag | None = None,
) -> int:
    """Point d'entrée. `transport` et `rag` permettent d'injecter des doublures (tests)."""
    args = _parser().parse_args(argv)
    try:
        active = settings if settings is not None else load_settings()
        if args.command == "verifier":
            return _verify(active, transport)
        if args.command == "indexer":
            return _index(_rag(active, rag), args)
        if args.command == "demander":
            return _ask(_rag(active, rag), args.question)
        if args.command == "evaluer":
            return _evaluate(active, _rag(active, rag), args, transport)
        if args.command == "preparer-relecture":
            return _prepare_review(active, _rag(active, rag), args, transport)
        if args.command == "compter-relecture":
            return _count_review(args)
        return _serve(_rag(active, rag), args)
    except (DependencyError, ValueError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rag_provence",
        description="Démonstration de l'assistant RAG Provence.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser(
        "verifier", help="vérifier Ollama, les modèles et Qdrant, et dire ce qui manque"
    )

    index = commands.add_parser(
        "indexer", help="indexer dans Qdrant les articles téléchargés"
    )
    index.add_argument("--donnees", type=Path, default=DEFAULT_DATA_DIR)
    index.add_argument(
        "--manifeste",
        type=Path,
        default=None,
        help="n'indexer que les articles de ce Manifeste, à la Révision listée, et "
        "signaler ceux dont le texte manque (par défaut : tous les textes téléchargés)",
    )
    index.add_argument(
        "--reindexer",
        action="store_true",
        help="remplacer l'index existant (obligatoire après un changement de modèle "
        "d'embeddings)",
    )

    ask = commands.add_parser("demander", help="poser une question")
    ask.add_argument("question")

    evaluate = commands.add_parser(
        "evaluer",
        help="mesurer hit@k et MRR avec et sans reranking sur le Jeu d'évaluation",
    )
    evaluate.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    evaluate.add_argument(
        "--sortie",
        type=Path,
        default=None,
        help="fichier de résultats JSON (par défaut : eval/results/resultats-AAAA-MM-JJ.json)",
    )

    review = commands.add_parser(
        "preparer-relecture",
        help="préparer le fichier de relecture manuelle de fidélité (champs vides)",
    )
    review.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    review.add_argument("--sortie", type=Path, default=DEFAULT_REVIEW)
    review.add_argument("--graine", type=int, default=DEFAULT_DRAW_SEED)
    review.add_argument("--taille", type=int, default=SAMPLE_SIZE)

    count = commands.add_parser(
        "compter-relecture", help="afficher les comptes bruts d'un fichier de relecture rempli"
    )
    count.add_argument("fichier", type=Path)

    serve = commands.add_parser("servir", help="lancer l'API web")
    serve.add_argument("--hote", default=DEFAULT_HOST)
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    return parser


def _rag(settings: Settings, injected: Rag | None) -> Rag:
    if injected is not None:
        return injected
    # Import tardif : l'assemblage réel n'est utile qu'aux commandes qui l'emploient.
    from rag_provence.wiring import build_rag

    return build_rag(settings)


def _verify(settings: Settings, transport: httpx.BaseTransport | None) -> int:
    report = HealthChecker(settings, transport=transport).check()
    for dependency in report.dependencies:
        state = "OK     " if dependency.ok else "MANQUE "
        print(f"{state}{dependency.name} : {dependency.message}")
    if report.ok:
        print("Tout est prêt.")
        return 0
    print("Corrigez les points signalés MANQUE, puis relancez la vérification.")
    return 1


def _index(rag: Rag, args: argparse.Namespace) -> int:
    downloaded = load_articles(args.donnees)
    if not downloaded:
        raise ValueError(
            f"aucun article dans {args.donnees} : lancez d'abord "
            "`python -m rag_provence.corpus telecharger`."
        )
    articles = downloaded
    if args.manifeste is not None:
        selection = select_by_manifest(load_manifest(args.manifeste), downloaded)
        _report_manifest_gaps(selection)
        articles = selection.articles
        if not articles:
            raise ValueError(
                f"aucun texte téléchargé ne correspond au Manifeste {args.manifeste} : "
                "lancez `python -m rag_provence.corpus telecharger`."
            )

    printer = _ProgressPrinter()
    if args.reindexer:
        print("Réindexation explicite : l'index existant est remplacé.")
        report = rag.reindex(articles, printer)
    else:
        report = rag.ingest(articles, printer)
    _print_report(report)
    return 0


# Une ligne de progression tous les 5 % des articles : lisible sur des milliers
# d'articles, sans inonder l'écran.
_PROGRESS_STEPS = 20


class _ProgressPrinter:
    def __init__(self) -> None:
        self._last_step = -1

    def __call__(self, progress: IngestionProgress) -> None:
        total = progress.articles_total
        step = progress.articles_done * _PROGRESS_STEPS // total if total else 0
        if step == self._last_step and progress.articles_done < total:
            return
        self._last_step = step
        print(
            f"Progression : {progress.articles_done}/{total} articles, "
            f"{progress.passages_done}/{progress.passages_total} Passages",
            flush=True,
        )


def _report_manifest_gaps(selection: ManifestSelection) -> None:
    for label, titles in (
        ("sans texte téléchargé", selection.not_downloaded),
        ("téléchargés dans une autre Révision que celle du Manifeste", selection.other_revision),
    ):
        if not titles:
            continue
        shown = ", ".join(titles[:MAX_TITLES_SHOWN])
        more = len(titles) - MAX_TITLES_SHOWN
        suffix = f" et {more} autres" if more > 0 else ""
        print(
            f"Attention : {len(titles)} articles du Manifeste {label} (ignorés) : "
            f"{shown}{suffix}.",
            file=sys.stderr,
        )
    if selection.outside_manifest:
        print(
            f"{selection.outside_manifest} textes téléchargés hors Manifeste (ignorés)."
        )


def _print_report(report: IngestionReport) -> None:
    print(
        f"Ingestion terminée : {_count(report.articles, 'article indexé', 'articles indexés')}, "
        f"{report.passages} Passages ({report.passages_embedded} calculés, "
        f"{report.passages_unchanged} déjà présents), "
        f"durée {_format_duration(report.seconds)}."
    )
    print(
        f"Articles : {report.articles_indexed} écrits (nouveaux ou modifiés), "
        f"{report.articles_unchanged} déjà à jour."
    )
    if report.unchanged:
        print(
            "L'index n'a pas changé : tous les articles étaient déjà indexés pour "
            "ces Révisions, ce découpage et ce modèle d'embeddings."
        )


def _count(number: int, singular: str, plural: str) -> str:
    return f"{number} {singular if number == 1 else plural}"


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s".replace(".", ",")
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest:02d} s"


def _ask(rag: Rag, question: str) -> int:
    answer = rag.ask(question)
    print(answer.text)
    if answer.sources:
        print()
        print("Sources citées :")
        for source in answer.sources:
            print(
                f"  [{source.number}] {source.article_title} > {source.section_title}"
                f" (révision {source.revision_id}) {source.permalink}"
            )
    return 0


def _evaluate(
    settings: Settings,
    rag: Rag,
    args: argparse.Namespace,
    transport: httpx.BaseTransport | None,
) -> int:
    questions = load_evaluation_set(args.questions)
    result = evaluate(
        rag,
        questions,
        settings,
        collect_model_versions(settings, transport),
        source=args.questions.name,
    )
    output: Path = args.sortie or DEFAULT_RESULTS_DIR / (
        f"resultats-{result['date'][:10]}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(format_table(result))
    print(f"Résultats écrits dans {output}.")
    return 0


def _prepare_review(
    settings: Settings,
    rag: Rag,
    args: argparse.Namespace,
    transport: httpx.BaseTransport | None,
) -> int:
    # Les verdicts saisis à la main ne se régénèrent pas : refuser avant toute génération.
    if args.sortie.is_file() and has_verdicts(args.sortie.read_text(encoding="utf-8")):
        raise ValueError(
            f"{args.sortie} contient déjà des verdicts : indiquer un autre fichier avec --sortie"
        )
    questions = load_evaluation_set(args.questions)
    text = build_review(
        rag,
        questions,
        settings,
        collect_model_versions(settings, transport),
        size=args.taille,
        seed=args.graine,
        source=args.questions.name,
    )
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(text, encoding="utf-8")
    print(f"Fichier de relecture écrit dans {args.sortie} (champs de verdict vides).")
    return 0


def _count_review(args: argparse.Namespace) -> int:
    if not args.fichier.is_file():
        raise ValueError(f"fichier introuvable : {args.fichier}")
    print(format_counts(count_verdicts(args.fichier.read_text(encoding="utf-8"))))
    return 0


def _serve(rag: Rag, args: argparse.Namespace) -> int:
    import uvicorn

    from rag_provence.api import create_app

    uvicorn.run(create_app(rag), host=args.hote, port=args.port)
    return 0
