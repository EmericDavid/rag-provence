"""Construction du Manifeste : parcours des catégories puis retrait des ébauches."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from .lengths import LengthDistribution, describe_lengths
from .manifest import Manifest, ManifestEntry
from .mediawiki import (
    CATEGORY_PREFIX,
    MediaWikiApi,
    batches,
    pages_of,
    paginate,
    query_params,
)
from .topics import (
    CategoryVisit,
    SuspectCategory,
    default_expected_terms,
    find_suspect_categories,
    significant_words,
)

# Nombre maximal d'identifiants de page par requête d'informations (limite de
# l'API MediaWiki pour un client sans droits particuliers).
INFO_BATCH_SIZE = 50
# Taille de page demandée pour les listes de membres d'une catégorie.
CATEGORY_PAGE_SIZE = "500"
ARTICLE_NAMESPACE = 0
CATEGORY_NAMESPACE = 14


@dataclass(frozen=True)
class Candidate:
    title: str
    page_id: int
    depth: int


@dataclass(frozen=True)
class BuildReport:
    manifest: Manifest
    # Longueurs de tous les articles examinés, y compris les ébauches retirées.
    distribution: LengthDistribution
    removed_as_stubs: int
    redirects_skipped: int
    missing_skipped: int
    cap_reached: bool
    categories_visited: int
    suspect_categories: tuple[SuspectCategory, ...]


def normalize_category(name: str) -> str:
    return name if name.startswith(CATEGORY_PREFIX) else CATEGORY_PREFIX + name


def build_manifest(
    api: MediaWikiApi,
    *,
    root: str,
    max_depth: int,
    max_articles: int,
    min_length: int = 0,
    expected_terms: Sequence[str] | None = None,
) -> BuildReport:
    """Parcourt les catégories depuis `root` et choisit les articles du Corpus.

    Les articles sont examinés par profondeur croissante puis par titre, pour que
    le choix soit le même quel que soit l'ordre des réponses de l'API. Les
    ébauches (taille du wikitexte en octets inférieure à `min_length`) sont
    retirées avant que le plafond `max_articles` ne s'applique.

    `expected_terms` remplace les termes par défaut du repérage des catégories
    hors sujet (voir `topics`).
    """
    root_category = normalize_category(root)
    candidates, visits = _crawl_categories(api, root_category, max_depth)
    ordered = sorted(candidates, key=lambda c: (c.depth, c.title, c.page_id))

    entries: list[ManifestEntry] = []
    lengths: list[int] = []
    stubs = redirects = missing = 0
    for batch in batches(ordered, INFO_BATCH_SIZE):
        if len(entries) >= max_articles:
            break
        infos = {
            page["pageid"]: page
            for page in pages_of(
                api.get(
                    query_params(
                        prop="info",
                        pageids="|".join(str(c.page_id) for c in batch),
                    )
                )
            )
        }
        for candidate in batch:
            if len(entries) >= max_articles:
                break
            info = infos.get(candidate.page_id)
            if info is None or info.get("missing"):
                missing += 1
                continue
            if info.get("redirect"):
                redirects += 1
                continue
            lengths.append(info["length"])
            if info["length"] < min_length:
                stubs += 1
                continue
            entries.append(
                ManifestEntry(candidate.title, candidate.page_id, info["lastrevid"])
            )

    manifest = Manifest(
        root=root_category,
        max_depth=max_depth,
        max_articles=max_articles,
        min_length=min_length,
        entries=tuple(sorted(entries, key=lambda e: e.page_id)),
    )
    if expected_terms is None:
        terms = default_expected_terms(visits)
    else:
        terms = frozenset().union(*(significant_words(t) for t in expected_terms))
    return BuildReport(
        manifest=manifest,
        distribution=describe_lengths(lengths),
        removed_as_stubs=stubs,
        redirects_skipped=redirects,
        missing_skipped=missing,
        cap_reached=len(entries) >= max_articles,
        categories_visited=len(visits),
        suspect_categories=find_suspect_categories(visits, terms),
    )


def _crawl_categories(
    api: MediaWikiApi, root_category: str, max_depth: int
) -> tuple[list[Candidate], list[CategoryVisit]]:
    depths = {root_category: 0}
    queue = deque([root_category])
    found: dict[int, Candidate] = {}
    visits: list[CategoryVisit] = []
    while queue:
        category = queue.popleft()
        depth = depths[category]
        articles, subcategories = _list_category(api, category)
        visits.append(CategoryVisit(category, depth, len(articles)))
        for page_id, title in articles:
            # Le parcours est en largeur : la première rencontre est la plus proche
            # de la racine.
            found.setdefault(page_id, Candidate(title, page_id, depth))
        if depth < max_depth:
            for name in sorted(subcategories):
                if name not in depths:
                    depths[name] = depth + 1
                    queue.append(name)
    return list(found.values()), visits


def _list_category(
    api: MediaWikiApi, category: str
) -> tuple[list[tuple[int, str]], list[str]]:
    articles: list[tuple[int, str]] = []
    subcategories: list[str] = []
    params = query_params(
        list="categorymembers",
        cmtitle=category,
        cmtype="page|subcat",
        cmlimit=CATEGORY_PAGE_SIZE,
    )
    for response in paginate(api, params):
        for member in response.get("query", {}).get("categorymembers", []):
            if member["ns"] == ARTICLE_NAMESPACE:
                articles.append((member["pageid"], member["title"]))
            elif member["ns"] == CATEGORY_NAMESPACE:
                subcategories.append(member["title"])
    return articles, subcategories
