"""Commandes de la démonstration.

    python -m rag_provence verifier              # état d'Ollama, des modèles et de Qdrant
    python -m rag_provence indexer [--reindexer] # indexe les articles téléchargés dans Qdrant
    python -m rag_provence demander "question"   # pose une question, affiche les Sources citées
    python -m rag_provence servir                # lance l'API web
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx

from rag_provence.config import Settings, load_settings
from rag_provence.corpus.storage import load_articles
from rag_provence.errors import DependencyError
from rag_provence.health import HealthChecker
from rag_provence.pipeline import Rag

DEFAULT_DATA_DIR = Path("data")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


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
        "--reindexer",
        action="store_true",
        help="remplacer l'index existant (obligatoire après un changement de modèle "
        "d'embeddings)",
    )

    ask = commands.add_parser("demander", help="poser une question")
    ask.add_argument("question")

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
    articles = load_articles(args.donnees)
    if not articles:
        raise ValueError(
            f"aucun article dans {args.donnees} : lancez d'abord "
            "`python -m rag_provence.corpus telecharger`."
        )
    if args.reindexer:
        rag.reindex(articles)
    else:
        rag.ingest(articles)
    print(f"{len(articles)} articles indexés dans la collection.")
    return 0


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


def _serve(rag: Rag, args: argparse.Namespace) -> int:
    import uvicorn

    from rag_provence.api import create_app

    uvicorn.run(create_app(rag), host=args.hote, port=args.port)
    return 0
