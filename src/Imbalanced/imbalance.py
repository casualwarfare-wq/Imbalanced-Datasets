import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.model_selection import TunedThresholdClassifierCV
from imblearn.pipeline import Pipeline
from Imbalanced.cost import fraud_cost
import sklearn
from sklearn.metrics import make_scorer
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
def models(random_state=42):
    return {'no_resampling': Pipeline([('model', RandomForestClassifier(random_state=random_state, n_jobs=-1))]),
                                       'random_oversampling': Pipeline([('oversampler', RandomOverSampler()),('model', RandomForestClassifier(random_state=random_state,n_jobs=-1))]),
                                       'smote': Pipeline([('smote', SMOTE(random_state=random_state)), ('model', RandomForestClassifier(random_state=random_state, n_jobs=-1))])}
def thresholdtuner(model: BaseEstimator, random_state=42, response:str = 'predict_proba', scoring=None, thresholds=100):
    if scoring is None:
        sklearn.set_config(enable_metadata_routing=True)
        scoring = make_scorer(fraud_cost).set_score_request(amount=True, fp_cost=True)
    return TunedThresholdClassifierCV(model,scoring=scoring, response_method=response, random_state=random_state,cv='prefit',refit=False,thresholds=thresholds)

def calibrate(model: BaseEstimator, method:str = 'sigmoid'):
    return CalibratedClassifierCV(FrozenEstimator(model),method=method,n_jobs=-1)

def time_split(
    X: pd.DataFrame,
    y: pd.Series,
    splits: np.ndarray[tuple[int], np.dtype[np.float64]],
    time_column: str,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Split the dataset and target into train, validation, and test sets by time.
    Parameters:
        X: The input features, including the time column.
        y: The target values, aligned with X.
        splits: Two strictly increasing fractions between 0 and 1.
        time_column: The name of the column containing the time values.
    Returns:
        X and y partitions in train, validation, and test order.
    """
    if time_column not in X.columns:
        raise ValueError(f"Time column '{time_column}' not found in X")

    splits = np.asarray(splits)
    if splits.shape != (2,) or not np.issubdtype(splits.dtype, np.number) or not np.all(np.isfinite(splits)) or not 0 < splits[0] < splits[1] < 1:
        raise ValueError("Splits must be two finite numbers strictly increasing between 0 and 1")

    row_count = len(X)
    if row_count == 0:
        raise ValueError("X must contain at least one row")
    first_rows = max(1, int(row_count * splits[0]))
    sec_rows = max(first_rows + 1, int(row_count * splits[1]))
    sec_rows = min(sec_rows, row_count)
    time_values = X[time_column]
    first_time = time_values.iloc[first_rows - 1]
    sec_time = time_values.iloc[sec_rows - 1]

    train_mask = (time_values <= first_time).to_numpy()
    valid_mask = ((time_values > first_time) & (time_values <= sec_time)).to_numpy()
    test_mask = (time_values > sec_time).to_numpy()

    X_train, y_train = X.iloc[train_mask], y.iloc[train_mask]
    X_valid, y_valid = X.iloc[valid_mask], y.iloc[valid_mask]
    X_test, y_test = X.iloc[test_mask], y.iloc[test_mask]

    return X_train, y_train, X_valid, y_valid, X_test, y_test



