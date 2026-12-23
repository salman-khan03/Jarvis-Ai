"""The few statistics the benchmark reports."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def ratio(flags: Iterable[bool]) -> float | None:
    """Share of true values, or None when there is nothing to measure."""
    values = list(flags)
    return sum(values) / len(values) if values else None


def recall_at(ranks: Sequence[int | None], k: int) -> float:
    """Share of questions whose first relevant passage is in the top `k` (ranks start at 1)."""
    return ratio(r is not None and r <= k for r in ranks) or 0.0


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile, so the result is always a value that was measured."""
    if not values:
        return None
    return sorted(values)[max(math.ceil(q / 100 * len(values)) - 1, 0)]
