"""Construction du Manifeste : parcours des catégories, ébauches, puis tirage.

Le parcours collecte tous les articles candidats jusqu'à la profondeur demandée.
Le plafond s'applique ensuite par un tirage déterministe sur l'ensemble des
candidats (hachage stable de la graine et de l'identifiant de page), pas par
l'ordre du parcours : un plafond appliqué dans l'ordre alphabétique des
catégories ou des titres biaiserait le Corpus vers le début de l'alphabet.
"""

import hashlib
import re
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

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
# Graine par défaut du tirage : une chaîne fixe, pour que deux personnes qui
# lancent la commande sans option obtiennent la même sélection. Elle est
# enregistrée dans le Manifeste.
DEFAULT_SEED = "rag-provence-v1"
# Nombre maximal de requêtes envoyées par une construction. Valeur de départ,
# non mesurée : large devant un parcours à la profondeur 2 de la région (des
# centaines de catégories, quelques centaines de lots de 50 articles), mais
# assez basse pour arrêter un parcours qui dérive à une profondeur trop grande.
DEFAULT_MAX_REQUESTS = 3000
# Nombre de premiers mots les plus fréquents rapportés.
TOP_FIRST_WORDS = 10
_WORD_SEPARATORS = re.compile(r"[\s\-'’]+")


class RequestLimitError(RuntimeError):
    """Le parcours demande plus de requêtes que le maximum autorisé."""


@dataclass(frozen=True)
class Candidate:
    title: str
    page_id: int


@dataclass(frozen=True)
class BuildReport:
    manifest: Manifest
    # Longueurs de tous les articles examinés, y compris les ébauches retirées.
    distribution: LengthDistribution
    # Longueurs des seuls articles retenus dans le Manifeste.
    retained_distribution: LengthDistribution
    removed_as_stubs: int
    redirects_skipped: int
    missing_skipped: int
    excluded_by_prefix: int
    # Articles éligibles avant le tirage (ni ébauche, ni redirection, ni exclu).
    candidates_count: int
    cap_reached: bool
    categories_visited: int
    requests_sent: int
    # Les premiers mots les plus fréquents des titres retenus, avec leur effectif.
    first_words: tuple[tuple[str, int], ...]
    suspect_categories: tuple[SuspectCategory, ...]


def normalize_category(name: str) -> str:
    return name if name.startswith(CATEGORY_PREFIX) else CATEGORY_PREFIX + name


def first_word(title: str) -> str:
    """Premier mot d'un titre : s'arrête à l'espace, au trait d'union, à l'apostrophe."""
    return _WORD_SEPARATORS.split(title.strip(), maxsplit=1)[0]


def draw_key(seed: str, page_id: int) -> str:
    """Clé de tri du tirage : hachage stable (sha256) de « graine:identifiant »."""
    return hashlib.sha256(f"{seed}:{page_id}".encode()).hexdigest()


class _RequestBudget:
    """Compte les requêtes envoyées et refuse d'en envoyer au-delà du maximum."""

    def __init__(self, api: MediaWikiApi, max_requests: int) -> None:
        self._api = api
        self._max_requests = max_requests
        self.sent = 0

    def get(self, params: Mapping[str, str]) -> dict[str, Any]:
        if self.sent >= self._max_requests:
            raise RequestLimitError(
                f"le parcours demande plus de {self._max_requests} requêtes à l'API : "
                "réduisez --profondeur, ou augmentez --requetes-max si vous acceptez "
                "ce volume de requêtes"
            )
        self.sent += 1
        return self._api.get(params)


@dataclass(frozen=True)
class _Eligible:
    entry: ManifestEntry
    length: int


def build_manifest(
    api: MediaWikiApi,
    *,
    root: str,
    max_depth: int,
    max_articles: int,
    min_length: int = 0,
    expected_terms: Sequence[str] | None = None,
    seed: str = DEFAULT_SEED,
    excluded_prefixes: Sequence[str] = (),
    max_requests: int = DEFAULT_MAX_REQUESTS,
) -> BuildReport:
    """Parcourt les catégories depuis `root` et choisit les articles du Corpus.

    1. Tous les articles (espace de noms principal) des catégories jusqu'à
       `max_depth` sont collectés, sans s'arrêter au plafond.
    2. Les titres qui commencent par un des `excluded_prefixes` sont retirés.
    3. Les redirections et les ébauches (wikitexte de moins de `min_length`
       octets) sont retirées : ce qui reste forme les candidats.
    4. Si les candidats dépassent `max_articles`, on garde ceux dont le hachage
       sha256 de « `seed`:identifiant de page » est le plus petit. Ce tirage ne
       dépend pas de l'ordre des réponses de l'API.

    `expected_terms` remplace les termes par défaut du repérage des catégories
    hors sujet (voir `topics`). Au-delà de `max_requests` requêtes, la
    construction s'arrête sur une `RequestLimitError`.
    """
    budget = _RequestBudget(api, max_requests)
    root_category = normalize_category(root)
    crawled, visits = _crawl_categories(budget, root_category, max_depth)
    prefixes = tuple(excluded_prefixes)
    kept = [c for c in crawled if not c.title.startswith(prefixes)] if prefixes else crawled
    excluded = len(crawled) - len(kept)

    eligible: list[_Eligible] = []
    lengths: list[int] = []
    stubs = redirects = missing = 0
    for batch in batches(sorted(kept, key=lambda c: c.page_id), INFO_BATCH_SIZE):
        infos = {
            page["pageid"]: page
            for page in pages_of(
                budget.get(
                    query_params(
                        prop="info",
                        pageids="|".join(str(c.page_id) for c in batch),
                    )
                )
            )
        }
        for candidate in batch:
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
            entry = ManifestEntry(candidate.title, candidate.page_id, info["lastrevid"])
            eligible.append(_Eligible(entry, info["length"]))

    drawn = sorted(
        eligible, key=lambda e: (draw_key(seed, e.entry.page_id), e.entry.page_id)
    )
    retained = drawn[:max_articles]

    manifest = Manifest(
        root=root_category,
        max_depth=max_depth,
        max_articles=max_articles,
        min_length=min_length,
        entries=tuple(sorted((e.entry for e in retained), key=lambda e: e.page_id)),
        seed=seed,
        excluded_prefixes=prefixes,
    )
    if expected_terms is None:
        terms = default_expected_terms(visits)
    else:
        terms = frozenset().union(*(significant_words(t) for t in expected_terms))
    words = Counter(first_word(e.entry.title) for e in retained)
    most_common = sorted(words.items(), key=lambda item: (-item[1], item[0]))
    return BuildReport(
        manifest=manifest,
        distribution=describe_lengths(lengths),
        retained_distribution=describe_lengths([e.length for e in retained]),
        removed_as_stubs=stubs,
        redirects_skipped=redirects,
        missing_skipped=missing,
        excluded_by_prefix=excluded,
        candidates_count=len(eligible),
        cap_reached=len(eligible) > max_articles,
        categories_visited=len(visits),
        requests_sent=budget.sent,
        first_words=tuple(most_common[:TOP_FIRST_WORDS]),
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
            found.setdefault(page_id, Candidate(title, page_id))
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
