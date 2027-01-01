import pytest

from eval.metrics import confidence_interval, hit, ndcg, reciprocal_rank, share_interval


def test_hit_needs_one_right_result_within_k() -> None:
    assert hit([False, False, True], 3) == 1
    assert hit([False, False, True], 2) == 0
    assert hit([], 5) == 0


def test_reciprocal_rank_uses_the_first_right_result() -> None:
    assert reciprocal_rank([False, True, True]) == 0.5
    assert reciprocal_rank([False, False]) == 0


def test_ndcg_is_one_for_the_best_order_and_lower_otherwise() -> None:
    assert ndcg([True, True, False], total_right=2, k=3) == 1
    assert ndcg([False, True, True], total_right=2, k=3) == pytest.approx(0.693, abs=0.001)
    # one of two right results is missing
    assert ndcg([True, False, False], total_right=2, k=3) == pytest.approx(0.613, abs=0.001)


def test_ndcg_does_not_expect_more_right_results_than_places() -> None:
    assert ndcg([True, True], total_right=9, k=2) == 1


def test_confidence_interval_is_wider_with_fewer_questions() -> None:
    few = confidence_interval([0, 1] * 5)
    many = confidence_interval([0, 1] * 50)

    assert few.mean == many.mean == 0.5
    assert few.low < many.low < 0.5 < many.high < few.high


def test_confidence_interval_is_the_same_every_time() -> None:
    assert confidence_interval([0, 1, 1]) == confidence_interval([0, 1, 1])


def test_share_interval_is_not_certain_when_every_answer_is_right() -> None:
    few = share_interval([1] * 5)
    many = share_interval([1] * 50)
    none = share_interval([0] * 5)

    assert few.mean == few.high == 1
    assert few.low == pytest.approx(0.478, abs=0.001)
    assert few.low < many.low < 1
    assert (none.mean, none.low) == (0, 0)
    assert none.high == pytest.approx(1 - few.low)


def test_share_interval_is_the_usual_one_for_mixed_answers() -> None:
    assert share_interval([0, 1, 1]) == confidence_interval([0, 1, 1])
