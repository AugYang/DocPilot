import pytest

from rag.evaluation.metrics import (
    hit_rate_at_k,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_with_multiple_relevant_documents() -> None:
    assert recall_at_k(["doc-a", "doc-x", "doc-b"], {"doc-a", "doc-b"}, 2) == 0.5
    assert recall_at_k(["doc-a", "doc-x", "doc-b"], {"doc-a", "doc-b"}, 3) == 1.0


def test_duplicate_document_ids_are_counted_once() -> None:
    ranking = ["doc-a", "doc-a", "doc-b"]
    assert recall_at_k(ranking, {"doc-b"}, 2) == 0.0
    assert hit_rate_at_k(ranking, {"doc-b"}, 2) == 0.0
    assert reciprocal_rank(ranking, {"doc-b"}, 2) == 0.0
    assert recall_at_k(ranking, {"doc-b"}, 3) == 1.0
    assert hit_rate_at_k(ranking, {"doc-b"}, 3) == 1.0
    assert reciprocal_rank(ranking, {"doc-b"}, 3) == pytest.approx(1 / 3)


def test_duplicate_chunks_do_not_increase_multi_document_recall() -> None:
    assert recall_at_k(["doc-a", "doc-a"], {"doc-a", "doc-b"}, 2) == 0.5


def test_hit_rate_and_empty_retrieval() -> None:
    assert hit_rate_at_k(["noise", "doc-a"], {"doc-a"}, 1) == 0.0
    assert hit_rate_at_k(["noise", "doc-a"], {"doc-a"}, 2) == 1.0
    assert recall_at_k([], {"doc-a"}, 3) == 0.0
    assert reciprocal_rank([], {"doc-a"}) == 0.0


def test_mrr() -> None:
    assert mean_reciprocal_rank([1.0, 0.5, 0.0]) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (recall_at_k, (["doc"], [], 1)),
        (hit_rate_at_k, (["doc"], [], 1)),
        (reciprocal_rank, (["doc"], [])),
    ],
)
def test_empty_ground_truth_is_invalid(function, args) -> None:
    with pytest.raises(ValueError, match="relevant_ids"):
        function(*args)


def test_invalid_k_and_empty_mrr_are_rejected() -> None:
    with pytest.raises(ValueError, match="k"):
        recall_at_k(["doc"], {"doc"}, 0)
    with pytest.raises(ValueError, match="at least one"):
        mean_reciprocal_rank([])
