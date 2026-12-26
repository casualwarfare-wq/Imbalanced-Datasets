import numpy as np
import pytest

from src.cost import cost_threshold, fraud_cost


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (1, 5 / 6),
        (5, 0.5),
        (10_000, 5 / (5 + 10_000)),
    ],
)
def test_cost_threshold_with_scalar_amount(amount, expected):
    assert cost_threshold(amount, fp_cost=5) == pytest.approx(expected)


def test_cost_threshold_with_numpy_array_returns_numpy_array():
    amount = np.array([1, 5, 10_000])

    result = cost_threshold(amount, fp_cost=5)

    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, 5 / (5 + amount))


@pytest.mark.parametrize("amount", [np.nan, -5])
def test_cost_threshold_rejects_invalid_scalar_amount(amount):
    with pytest.raises(ValueError):
        cost_threshold(amount)


@pytest.mark.parametrize(
    "amount",
    [
        np.array([1, np.nan]),
        np.array([1, -5]),
    ],
)
def test_cost_threshold_rejects_invalid_array_amount(amount):
    with pytest.raises(ValueError):
        cost_threshold(amount)


def test_fraud_cost_adds_false_positive_and_missed_fraud_costs():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([1, 0, 1, 0])
    amount = np.array([100, 7, 9, 10])

    assert fraud_cost(y_true, y_pred, amount, fp_cost=5) == -12


def test_fraud_cost_charges_false_positives_when_no_fraud_is_missed():
    y_true = np.array([0, 1])
    y_pred = np.array([1, 1])
    amount = np.array([100, 7])

    assert fraud_cost(y_true, y_pred, amount, fp_cost=5) == -5
