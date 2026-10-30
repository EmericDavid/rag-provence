"""Commande de constitution du Corpus.

    python -m rag_provence.corpus construire   # parcourt les catégories, écrit le Manifeste
    python -m rag_provence.corpus telecharger  # télécharge les textes d'un Manifeste existant

Le contact inscrit dans le User-Agent se lit dans la variable d'environnement
RAG_WIKIMEDIA_CONTACT (adresse e-mail ou URL).
"""

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..config import load_settings
from .building import (
    DEFAULT_MAX_REQUESTS,
    DEFAULT_SEED,
    TOP_FIRST_WORDS,
    BuildReport,
    RequestLimitError,
    build_manifest,
)
from .downloading import DownloadReport, download_texts
from .http import ContactMissingError, HttpMediaWikiApi
from .manifest import load_manifest, write_manifest
from .mediawiki import MediaWikiApi, MediaWikiError

DEFAULT_ROOT = "Catégorie:Provence-Alpes-Côte d'Azur"
DEFAULT_MANIFEST = Path("corpus") / "manifeste.json"
DEFAULT_DATA_DIR = Path("data")
# Plafond du Corpus : environ 3 000 articles.
DEFAULT_MAX_ARTICLES = 3000
# Valeur de départ, non mesurée : à régler en lisant les catégories parcourues.
DEFAULT_MAX_DEPTH = 2
# Aucun article n'est retiré tant que le seuil n'est pas fixé d'après la
# distribution réelle des longueurs : on la lit avec ce seuil nul.
DEFAULT_MIN_LENGTH = 0
# Nombre maximal de catégories hors sujet listées à l'écran.
MAX_SUSPECTS_SHOWN = 50
MAX_TITLES_SHOWN = 20


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    api: MediaWikiApi | None = None,
) -> int:
    """Point d'entrée. `api` permet d'injecter une API simulée (tests)."""
    args = _parser().parse_args(argv)
    try:
        client = api if api is not None else _real_api(environ)
        if args.command == "construire":
            return _build(client, args)
        return _download(client, args)
    except (ContactMissingError, MediaWikiError, RequestLimitError, ValueError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 2


def _real_api(environ: Mapping[str, str] | None) -> MediaWikiApi:
    settings = load_settings(os.environ if environ is None else environ)
    return HttpMediaWikiApi(settings.wikimedia_contact)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rag_provence.corpus",
        description="Constitue le Corpus à partir de l'API MediaWiki de Wikipédia FR.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser(
        "construire", help="parcourir les catégories et écrire le Manifeste"
    )
    build.add_argument("--racine", default=DEFAULT_ROOT)
    build.add_argument("--profondeur", type=int, default=DEFAULT_MAX_DEPTH)
    build.add_argument("--plafond", type=int, default=DEFAULT_MAX_ARTICLES)
    build.add_argument(
        "--seuil",
        type=int,
        default=DEFAULT_MIN_LENGTH,
        help="longueur minimale (octets de wikitexte) sous laquelle un article est "
        "une ébauche retirée ; à fixer après lecture de la distribution",
    )
    build.add_argument(
        "--termes",
        help="termes attendus dans les noms de catégories, séparés par des virgules "
        "(par défaut : mots de la racine et de ses sous-catégories directes)",
    )
    build.add_argument(
        "--graine",
        default=DEFAULT_SEED,
        help="graine du tirage qui applique le plafond ; enregistrée dans le "
        f"Manifeste (défaut : {DEFAULT_SEED})",
    )
    build.add_argument(
        "--exclure-prefixe",
        action="append",
        default=[],
        metavar="PREFIXE",
        help="retire des candidats les titres qui commencent par ce préfixe "
        "(par exemple Liste) ; option répétable, aucune exclusion par défaut",
    )
    build.add_argument(
        "--requetes-max",
        type=int,
        default=DEFAULT_MAX_REQUESTS,
        help="nombre maximal de requêtes envoyées à l'API avant d'arrêter la "
        f"construction (défaut : {DEFAULT_MAX_REQUESTS})",
    )
    build.add_argument("--manifeste", type=Path, default=DEFAULT_MANIFEST)

    download = commands.add_parser(
        "telecharger", help="télécharger les textes d'un Manifeste existant"
    )
    download.add_argument("--manifeste", type=Path, default=DEFAULT_MANIFEST)
    download.add_argument("--donnees", type=Path, default=DEFAULT_DATA_DIR)
    return parser


def _build(api: MediaWikiApi, args: argparse.Namespace) -> int:
    terms = [t.strip() for t in args.termes.split(",")] if args.termes else None
    report = build_manifest(
        api,
        root=args.racine,
        max_depth=args.profondeur,
        max_articles=args.plafond,
        min_length=args.seuil,
        expected_terms=terms,
        seed=args.graine,
        excluded_prefixes=args.exclure_prefixe,
        max_requests=args.requetes_max,
    )
    write_manifest(report.manifest, args.manifeste)
    _print_build_report(report, args.manifeste)
    return 0


def _print_build_report(report: BuildReport, manifest_path: Path) -> None:
    manifest = report.manifest
    print(f"Manifeste écrit : {manifest_path}")
    print(f"Candidats avant tirage : {report.candidates_count}")
    print(f"Articles retenus : {len(manifest.entries)}")
    if report.cap_reached:
        print(
            f"Plafond de {manifest.max_articles} articles atteint : tirage "
            f"déterministe (graine « {manifest.seed} ») parmi tous les candidats."
        )
    if manifest.excluded_prefixes:
        shown = ", ".join(f"« {p} »" for p in manifest.excluded_prefixes)
        print(f"Titres exclus par préfixe ({shown}) : {report.excluded_by_prefix}")
    print(f"Ébauches retirées : {report.removed_as_stubs} (seuil : {manifest.min_length} octets)")
    print(f"Redirections ignorées : {report.redirects_skipped}")
    print(f"Pages absentes ignorées : {report.missing_skipped}")
    print(f"Catégories parcourues : {report.categories_visited}")
    print(f"Requêtes envoyées : {report.requests_sent}")

    print()
    print(
        f"Répartition par premier mot des titres retenus "
        f"({TOP_FIRST_WORDS} plus fréquents) :"
    )
    for word, count in report.first_words:
        print(f"  {word} : {count}")

    retained = report.retained_distribution
    if retained.count:
        print()
        print(f"Longueurs des {retained.count} articles retenus (octets de wikitexte) :")
        print(f"  minimum {retained.minimum}, maximum {retained.maximum}")
        print(
            "  percentiles : "
            + ", ".join(f"{p} % : {v}" for p, v in retained.percentiles.items())
        )

    distribution = report.distribution
    print()
    print(
        f"Distribution des longueurs (octets de wikitexte, "
        f"{distribution.count} articles examinés, ébauches comprises) :"
    )
    if distribution.count:
        print(f"  minimum {distribution.minimum}, maximum {distribution.maximum}")
        print(
            "  percentiles : "
            + ", ".join(f"{p} % : {v}" for p, v in distribution.percentiles.items())
        )
        for label, count in distribution.histogram:
            print(f"  {label:>14} : {count}")
    if manifest.min_length == 0:
        print("Aucun seuil appliqué : fixer --seuil d'après cette distribution.")

    print()
    suspects = report.suspect_categories
    print(f"Catégories qui semblent hors sujet ({len(suspects)}, repérage lexical) :")
    for suspect in suspects[:MAX_SUSPECTS_SHOWN]:
        print(
            f"  profondeur {suspect.depth} : {suspect.name} "
            f"({suspect.article_count} articles)"
        )
    if len(suspects) > MAX_SUSPECTS_SHOWN:
        print(f"  ... et {len(suspects) - MAX_SUSPECTS_SHOWN} autres")


def _download(api: MediaWikiApi, args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifeste)
    report = download_texts(api, manifest, args.donnees)
    _print_download_report(report, args.donnees)
    return 0


def _print_download_report(report: DownloadReport, data_dir: Path) -> None:
    print(f"Textes écrits : {report.saved} (dans {data_dir})")
    print(f"Textes déjà présents : {report.already_present}")
    problems = (
        ("Révision modifiée depuis le Manifeste", report.revision_changed),
        ("Page absente", report.missing),
        ("Page devenue une redirection", report.redirected),
        ("Page sans texte", report.without_text),
    )
    for label, titles in problems:
        if not titles:
            continue
        shown = ", ".join(titles[:MAX_TITLES_SHOWN])
        hidden = len(titles) - MAX_TITLES_SHOWN
        more = f" ... et {hidden} autres" if hidden > 0 else ""
        print(f"{label} ({len(titles)}) : {shown}{more}")


if __name__ == "__main__":
    raise SystemExit(main())
