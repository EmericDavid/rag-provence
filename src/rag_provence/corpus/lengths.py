"""Distribution des longueurs d'articles, pour fixer le seuil des ébauches."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

PERCENTILES = (10, 25, 50, 75, 90)

# Bornes (en octets) du histogramme affiché. Choix d'affichage, sans lien avec le
# seuil retenu, qui se fixe en lisant les percentiles et le histogramme.
HISTOGRAM_EDGES = (500, 1000, 2000, 5000, 10000, 20000)


@dataclass(frozen=True)
class LengthDistribution:
    """Longueurs du wikitexte, en octets, des articles examinés."""

    count: int
    minimum: int
    maximum: int
    percentiles: dict[int, int]
    # Étiquette de tranche et nombre d'articles, dans l'ordre des longueurs.
    histogram: tuple[tuple[str, int], ...]


def describe_lengths(lengths: Sequence[int]) -> LengthDistribution:
    ordered = sorted(lengths)
    if not ordered:
        return LengthDistribution(0, 0, 0, {}, ())
    return LengthDistribution(
        count=len(ordered),
        minimum=ordered[0],
        maximum=ordered[-1],
        percentiles={p: _nearest_rank(ordered, p) for p in PERCENTILES},
        histogram=_histogram(ordered),
    )


def _nearest_rank(ordered: Sequence[int], percentile: int) -> int:
    rank = math.ceil(percentile / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _histogram(ordered: Sequence[int]) -> tuple[tuple[str, int], ...]:
    lower_bounds = (0, *HISTOGRAM_EDGES)
    rows: list[tuple[str, int]] = []
    for index, lower in enumerate(lower_bounds):
        if index + 1 < len(lower_bounds):
            upper = lower_bounds[index + 1]
            label = f"{lower} à {upper - 1}"
            count = sum(1 for value in ordered if lower <= value < upper)
        else:
            label = f"{lower} et plus"
            count = sum(1 for value in ordered if value >= lower)
        rows.append((label, count))
    return tuple(rows)
