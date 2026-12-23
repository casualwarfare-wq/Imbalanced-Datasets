import pytest

from src.cost import cost


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (0, 1.0),
        (5, 0.5),
        (10_000, 5 / (5 + 10_000)),
    ],
)
def test_cost_with_scalar_amount(amount, expected):
    assert cost(amount) == pytest.approx(expected)
