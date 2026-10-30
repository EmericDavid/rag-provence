"""Métriques de recherche : hit@k et MRR.

Fonctions pures, indépendantes de l'exécution de la recherche. Chaque question
est décrite par les Passages retournés, dans l'ordre, chacun désigné par
l'identifiant de page de son article, et par ses Articles de référence.

Un Passage retourné est correct s'il provient d'un Article de référence de la
question. Le rang compte les Passages tels qu'ils sont retournés,
sans dédoublonner par article. Les Questions sans réponse n'ont pas d'Article
de référence : elles sont exclues des moyennes.
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class QuestionResult:
    """Ce que la recherche a retourné pour une question du Jeu d'évaluation.

    `reference_page_ids` vaut `None` pour une Question sans réponse.
    """

    returned_page_ids: tuple[int, ...]
    reference_page_ids: frozenset[int] | None


def hit_at_k(results: Sequence[QuestionResult], k: int) -> float:
    """Part des questions pour lesquelles un des k premiers Passages est correct.

    Par question : 1 si au moins un des k premiers Passages provient d'un
    Article de référence, 0 sinon. Le résultat est la moyenne de ces valeurs.
    """
    if k < 1:
        raise ValueError(f"k doit être un entier strictement positif, reçu {k}.")
    ranks = _first_correct_ranks(results)
    hits = [1 if rank is not None and rank <= k else 0 for rank in ranks]
    return sum(hits) / len(hits)


def mean_reciprocal_rank(results: Sequence[QuestionResult]) -> float:
    """Moyenne de l'inverse du rang du premier Passage correct (MRR).

    Par question : 1 / rang du premier Passage provenant d'un Article de
    référence (1 pour le rang 1, 1/2 pour le rang 2, etc.), 0 s'il n'apparaît
    pas.
    """
    ranks = _first_correct_ranks(results)
    reciprocal_ranks = [0.0 if rank is None else 1 / rank for rank in ranks]
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def _first_correct_ranks(results: Sequence[QuestionResult]) -> list[int | None]:
    """Rang (à partir de 1) du premier Passage correct de chaque question évaluable."""
    ranks: list[int | None] = []
    for result in results:
        references = result.reference_page_ids
        if references is None:
            continue
        if not references:
            raise ValueError(
                "Une question évaluable doit avoir au moins un Article de référence "
                "(une Question sans réponse se note None)."
            )
        ranks.append(
            next(
                (
                    rank
                    for rank, page_id in enumerate(result.returned_page_ids, start=1)
                    if page_id in references
                ),
                None,
            )
        )
    if not ranks:
        raise ValueError(
            "Aucune question évaluable : le jeu est vide ou ne contient que des "
            "Questions sans réponse."
        )
    return ranks
