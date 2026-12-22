"""Pure-Python information-retrieval metrics."""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def _validate_inputs(relevant_ids: Iterable[str], k: int) -> set[str]:
    if k <= 0:
        raise ValueError("k must be greater than zero")
    relevant = {item for item in relevant_ids if item}
    if not relevant:
        raise ValueError("relevant_ids must contain at least one identifier")
    return relevant


def _top_k_slots(retrieved_ids: Sequence[str], k: int) -> Sequence[str]:
    """Return the original top-k ranking slots without rank compression."""
    return retrieved_ids[:k]


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Return document/chunk recall within the original top-k ranking slots.

    Repeated identifiers are counted once for coverage, but still occupy their
    original slots. Callers choose document IDs for document-level evaluation or
    chunk IDs for chunk-level evaluation.
    """
    relevant = _validate_inputs(relevant_ids, k)
    retrieved = {item for item in _top_k_slots(retrieved_ids, k) if item}
    return len(retrieved & relevant) / len(relevant)


def hit_rate_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Return 1.0 when top-k contains at least one relevant ID, else 0.0."""
    relevant = _validate_inputs(relevant_ids, k)
    retrieved = {item for item in _top_k_slots(retrieved_ids, k) if item}
    return float(bool(retrieved & relevant))


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int | None = None,
) -> float:
    """Return reciprocal rank using original slots, including duplicate chunks."""
    limit = len(retrieved_ids) if k is None else k
    relevant = _validate_inputs(relevant_ids, limit if limit > 0 else 1)
    if not retrieved_ids:
        return 0.0
    for rank, identifier in enumerate(_top_k_slots(retrieved_ids, limit), start=1):
        if identifier in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(reciprocal_ranks: Iterable[float]) -> float:
    """Return the arithmetic mean of per-query reciprocal ranks."""
    values = list(reciprocal_ranks)
    if not values:
        raise ValueError("reciprocal_ranks must contain at least one value")
    return sum(values) / len(values)
