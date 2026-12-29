import numpy as np
import pandas as pd
import pytest

from Imbalanced.cost import cost_threshold, fraud_cost, total_cost

FP_COST = 5
MIN_COST = 50


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (1, FP_COST / (FP_COST + MIN_COST)),
        (5, FP_COST / (FP_COST + MIN_COST)),
        (MIN_COST, FP_COST / (FP_COST + MIN_COST)),
        (10_000, FP_COST / (FP_COST + 10_000)),
    ],
)
def test_cost_threshold_with_scalar_amount(amount, expected):
    assert cost_threshold(amount, fp_cost=FP_COST, min_cost=MIN_COST) == pytest.approx(expected)


def test_cost_threshold_uses_custom_minimum_cost():
    assert cost_threshold(1, fp_cost=FP_COST, min_cost=2) == pytest.approx(FP_COST / 7)


@pytest.mark.parametrize("min_cost", [np.nan, -3, 0])
def test_cost_threshold_rejects_invalid_min_cost_even_for_zero_amount(min_cost):
    with pytest.raises(ValueError, match="minimum cost"):
        cost_threshold(0, fp_cost=FP_COST, min_cost=min_cost)


def test_cost_threshold_with_numpy_array_returns_numpy_array():
    amount = np.array([1, 5, 10_000])

    result = cost_threshold(amount, fp_cost=FP_COST, min_cost=MIN_COST)

    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(
        result,
        [
            FP_COST / (FP_COST + MIN_COST),
            FP_COST / (FP_COST + MIN_COST),
            FP_COST / (FP_COST + 10_000),
        ],
    )


def test_cost_threshold_does_not_increase_as_amount_increases():
    amounts = np.array([0, 1, MIN_COST, 20, 100, 10_000])

    thresholds = cost_threshold(amounts, fp_cost=FP_COST, min_cost=MIN_COST)

    assert np.all(np.diff(thresholds) <= 0)


def test_cost_threshold_with_pandas_series_returns_numpy_array():
    amount = pd.Series([1, 0, 10_000], index=["a", "b", "c"])

    result = cost_threshold(amount, fp_cost=FP_COST, min_cost=MIN_COST)

    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(
        result,
        [
            FP_COST / (FP_COST + MIN_COST),
            FP_COST / (FP_COST + MIN_COST),
            FP_COST / (FP_COST + 10_000),
        ],
    )


@pytest.mark.parametrize("amount", [np.nan, -1])
def test_cost_threshold_rejects_corrupt_scalar_amount(amount):
    with pytest.raises(ValueError, match="positive finite amount"):
        cost_threshold(amount, min_cost=MIN_COST)


@pytest.mark.parametrize("amount", [0, 0.0, np.int64(0), np.float64(0)])
def test_cost_threshold_accepts_zero_scalar_amount(amount):
    assert cost_threshold(amount, fp_cost=FP_COST, min_cost=MIN_COST) == pytest.approx(
        FP_COST / (FP_COST + MIN_COST)
    )


@pytest.mark.parametrize(
    "amount",
    [
        np.array([1, np.nan]),
        np.array([1, -1]),
        np.array([1, np.inf]),
        np.array([1, -np.inf]),
        pd.Series([1, np.nan]),
        pd.Series([1, -1]),
    ],
)
def test_cost_threshold_rejects_corrupt_array_or_series_amount(amount):
    with pytest.raises(ValueError, match="positive finite amount"):
        cost_threshold(amount, min_cost=MIN_COST)


def test_cost_threshold_does_not_mutate_numpy_array():
    amount = np.array([0, 5, 10_000])
    original = amount.copy()

    result = cost_threshold(amount, fp_cost=FP_COST, min_cost=MIN_COST)

    np.testing.assert_array_equal(amount, original)
    np.testing.assert_allclose(
        result,
        [
            FP_COST / (FP_COST + MIN_COST),
            FP_COST / (FP_COST + MIN_COST),
            FP_COST / (FP_COST + 10_000),
        ],
    )


def test_cost_threshold_does_not_mutate_pandas_series():
    amount = pd.Series([0, 5, 10_000], index=["a", "b", "c"])
    original = amount.copy()

    result = cost_threshold(amount, fp_cost=FP_COST, min_cost=MIN_COST)

    pd.testing.assert_series_equal(amount, original)
    np.testing.assert_allclose(
        result,
        [
            FP_COST / (FP_COST + MIN_COST),
            FP_COST / (FP_COST + MIN_COST),
            FP_COST / (FP_COST + 10_000),
        ],
    )


def test_fraud_cost_and_total_cost_agree_for_same_model_predictions():
    y_true = np.array([0, 1, 1, 0, 1])
    p_fraud = np.array([0.2, 0.8, 0.3, 0.7, 0.9])
    amount = np.array([10, 100, 25, 70, 200])
    threshold = 0.5
    y_pred = (p_fraud >= threshold).astype(int)

    positive_cost = total_cost(y_true, p_fraud, amount, threshold)
    scoring_cost = fraud_cost(y_true, y_pred, amount)

    assert abs(scoring_cost) == positive_cost


def test_total_cost_charges_min_cost_for_missed_one_unit_fraud():
    total = total_cost(
        y_true=np.array([1]),
        p_fraud=np.array([0.0]),
        amount=np.array([1.0]),
        threshold=0.5,
        min_cost=MIN_COST,
    )

    assert total == MIN_COST


@pytest.mark.parametrize("fp_cost", [-1, -5.5])
def test_cost_threshold_rejects_negative_fp_cost(fp_cost):
    with pytest.raises(ValueError, match="False Postive Cost"):
        cost_threshold(10, fp_cost=fp_cost, min_cost=MIN_COST)


@pytest.mark.parametrize("fp_cost", [np.nan, np.inf, -np.inf, "5", None, np.array([5])])
def test_cost_threshold_rejects_non_finite_or_non_numeric_fp_cost(fp_cost):
    with pytest.raises(ValueError, match="False Postive Cost"):
        cost_threshold(10, fp_cost=fp_cost, min_cost=MIN_COST)

def test_fraud_cost_adds_false_positive_and_missed_fraud_costs():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([1, 0, 1, 0])
    amount = np.array([100, 7, 9, 10])

    assert fraud_cost(y_true, y_pred, amount, fp_cost=5, min_cost=MIN_COST) == -(
        5 + MIN_COST
    )


def test_fraud_cost_charges_false_positives_when_no_fraud_is_missed():
    y_true = np.array([0, 1])
    y_pred = np.array([1, 1])
    amount = np.array([100, 7])

    assert fraud_cost(y_true, y_pred, amount, fp_cost=5) == -5
