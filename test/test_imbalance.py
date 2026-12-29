import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import calibration_curve
from Imbalanced.imbalance import time_split


@pytest.mark.parametrize("splits", [[0.3, 0.6]])
def test_time_split_uses_row_percentages_and_assigns_each_boundary_once(splits):
    index = pd.Index(range(10))
    X = pd.DataFrame({"time": index, "value": index}, index=index)
    y = pd.Series(index, index=index)

    X_train, y_train, X_valid, y_valid, X_test, y_test = time_split(
        X, y, splits, "time"
    )

    expected_indexes = ([0, 1, 2], [3, 4, 5], [6, 7, 8, 9])
    for X_part, y_part, expected in zip(
        (X_train, X_valid, X_test),
        (y_train, y_valid, y_test),
        expected_indexes,
    ):
        assert X_part.index.tolist() == expected
        assert y_part.index.tolist() == expected

    partition_indexes = [
        set(X_train.index),
        set(X_valid.index),
        set(X_test.index),
    ]
    assert partition_indexes[0].isdisjoint(partition_indexes[1])
    assert partition_indexes[0].isdisjoint(partition_indexes[2])
    assert partition_indexes[1].isdisjoint(partition_indexes[2])
    assert set.union(*partition_indexes) == set(index)


def test_time_split_keeps_duplicate_time_values_in_one_partition():
    time = [0, 1, 1, 2, 3, 3, 3, 4, 5, 6]
    index = pd.Index(range(len(time)))
    X = pd.DataFrame({"time": time, "value": index}, index=index)
    y = pd.Series(index, index=index)

    X_train, y_train, X_valid, y_valid, X_test, y_test = time_split(
        X, y, [0.3, 0.6], "time"
    )

    assert X_train["time"].tolist() == [0, 1, 1]
    assert X_valid["time"].tolist() == [2, 3, 3, 3]
    assert X_test["time"].tolist() == [4, 5, 6]
    assert X_train.index.tolist() == y_train.index.tolist()
    assert X_valid.index.tolist() == y_valid.index.tolist()
    assert X_test.index.tolist() == y_test.index.tolist()
    assert X_train["time"].max() < X_valid["time"].min()
    assert X_valid["time"].max() < X_test["time"].min()


def test_time_split_sorts_unsorted_rows_before_creating_partitions():
    time = [9, 0, 8, 1, 7, 2, 6, 3, 5, 4]
    index = pd.Index(range(len(time)))
    X = pd.DataFrame({"time": time, "value": index}, index=index)
    y = pd.Series(index, index=index)

    X_train, y_train, X_valid, y_valid, X_test, y_test = time_split(
        X, y, [0.3, 0.6], "time"
    )

    assert X_train["time"].tolist() == [0, 1, 2]
    assert X_valid["time"].tolist() == [3, 4, 5]
    assert X_test["time"].tolist() == [6, 7, 8, 9]
    assert X_train.index.tolist() == y_train.index.tolist()
    assert X_valid.index.tolist() == y_valid.index.tolist()
    assert X_test.index.tolist() == y_test.index.tolist()
    assert X_train["time"].max() < X_valid["time"].min()
    assert X_valid["time"].max() < X_test["time"].min()
    assert set(X_train.index) | set(X_valid.index) | set(X_test.index) == set(index)


def test_time_split_rejects_missing_time_at_a_split_point():
    time = [0, 1, np.nan, 3, 4, 5, 6, 7, 8, 9]
    index = pd.Index(range(len(time)))
    X = pd.DataFrame({"time": time, "value": index}, index=index)
    y = pd.Series(index, index=index)

    with pytest.raises(ValueError):
        time_split(X, y, [0.3, 0.6], "time")


def test_time_split_rejects_times_that_cannot_form_three_partitions():
    index = pd.Index(range(10))
    X = pd.DataFrame({"time": [1] * 10, "value": index}, index=index)
    y = pd.Series(index, index=index)

    with pytest.raises(ValueError):
        time_split(X, y, [0.3, 0.6], "time")


def test_time_split_uses_named_index_as_time_column():
    time = pd.Index(range(10), name="time")
    X = pd.DataFrame({"value": range(10)}, index=time)
    y = pd.Series(range(10), index=time)

    X_train, y_train, X_valid, y_valid, X_test, y_test = time_split(
        X, y, [0.3, 0.6], "time"
    )

    expected_indexes = ([0, 1, 2], [3, 4, 5], [6, 7, 8, 9])
    for X_part, y_part, expected in zip(
        (X_train, X_valid, X_test),
        (y_train, y_valid, y_test),
        expected_indexes,
    ):
        assert X_part.index.tolist() == expected
        assert y_part.index.tolist() == expected
        assert "time" not in X_part.columns


@pytest.mark.parametrize(
    "splits",
    [
        [-0.1, 0.6],
        [0.3, 1.1],
        [np.nan, 0.6],
        [0.3, np.inf],
        [0, 0.6],
        [0.3, 1],
        [0.6, 0.3],
        [0.3],
        [0.2, 0.4, 0.6],
        ["0.3", "0.6"],
    ],
)
def test_time_split_rejects_invalid_splits(splits):
    index = pd.Index(range(10))
    X = pd.DataFrame({"time": index, "value": index}, index=index)
    y = pd.Series(index, index=index)

    with pytest.raises(ValueError, match="two finite numbers strictly increasing between 0 and 1"):
        time_split(X, y, splits, "time")


def test_time_split_rejects_missing_time_column():
    X = pd.DataFrame({"value": range(10)})
    y = pd.Series(range(10))

    with pytest.raises(ValueError, match="Time column 'time' not found"):
        time_split(X, y, [0.3, 0.6], "time")


def test_calibration_curve_toy_positives_are_not_all_zero_bins():
    y_true = np.tile(np.array([0, 1]), 10)
    y_score = np.repeat(np.linspace(0.05, 0.95, 10), 2)

    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true,
        y_score,
        pos_label=1,
        n_bins=10,
        strategy="uniform",
    )

    assert fraction_of_positives.shape == (10,)
    assert mean_predicted_value.shape == (10,)
    assert np.any(fraction_of_positives != 0)

