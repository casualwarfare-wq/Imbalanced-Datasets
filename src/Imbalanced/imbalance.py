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
def models(random_state=42, n_jobs=-1):
    """
    Create pipelines for classification without resampling and with two
    oversampling strategies.

    Parameters:
        random_state: Seed used by the random forest and oversamplers.
        n_jobs: Number of parallel jobs used by each random forest.
    Returns:
        dict: Pipelines keyed by "no_resampling", "random_oversampling",
            and "smote".
    Raises:
        ValueError: If an underlying estimator rejects the supplied
            configuration.
    """
    return {'no_resampling': Pipeline([('model', RandomForestClassifier(random_state=random_state, n_jobs=n_jobs))]),
                                       'random_oversampling': Pipeline([('oversampler', RandomOverSampler(random_state=random_state)),('model', RandomForestClassifier(random_state=random_state,n_jobs=n_jobs))]),
                                       'smote': Pipeline([('smote', SMOTE(random_state=random_state)), ('model', RandomForestClassifier(random_state=random_state, n_jobs=n_jobs))])}
def thresholdtuner(model: BaseEstimator, random_state=42, response:str = 'predict_proba', scoring=None, thresholds=100, cv=5):
    """
    Configure cross-validated decision-threshold tuning for a classifier.

    Parameters:
        model: Classifier whose decision threshold will be tuned.
        random_state: Seed used for randomized cross-validation behavior.
        response: Model response method used to obtain scores, such as
            "predict_proba" or "decision_function".
        scoring: Scoring function used to select the threshold. If None, a
            scorer based on fraud_cost is created.
        thresholds: Number of candidate thresholds or explicit candidate
            threshold values.
        cv: Cross-validation strategy or number of folds.
    Returns:
        TunedThresholdClassifierCV: An estimator configured to select a
            decision threshold using cross-validation.
    Raises:
        ValueError: If the underlying estimator rejects the supplied
            configuration.
    """
    if scoring is None:
        sklearn.set_config(enable_metadata_routing=True)
        scoring = make_scorer(fraud_cost).set_score_request(amount=True, fp_cost=True, min_cost=True)
    return TunedThresholdClassifierCV(model,scoring=scoring, response_method=response, random_state=random_state,cv=cv,thresholds=thresholds)

def calibrate(model: BaseEstimator, method:str = 'sigmoid', cv=5, n_jobs=1):
    """
    Configure probability calibration for a classifier.

    Parameters:
        model: Classifier whose predicted probabilities will be calibrated.
        method: Calibration method, typically "sigmoid" or "isotonic".
        cv: Cross-validation strategy or number of folds used for calibration.
        n_jobs: number for jobs for calibration to run in parallel 
    Returns:
        CalibratedClassifierCV: An estimator configured to calibrate the
            model's predicted probabilities.
    Raises:
        ValueError: If the underlying estimator rejects the supplied
            configuration.
    """
    return CalibratedClassifierCV(model,method=method,n_jobs=n_jobs, cv=cv)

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
    Raises:
        ValueError: If the time column is missing, splits are not two finite
            increasing fractions between 0 and 1, X is empty, time values are
            invalid, or the times cannot form three nonempty partitions.
    """
    if time_column != X.index.name and time_column not in X.columns:
        raise ValueError(f"Time column '{time_column}' not found in X")

    splits = np.asarray(splits)
    if splits.shape != (2,) or not np.issubdtype(splits.dtype, np.number) or not np.all(np.isfinite(splits)) or not 0 < splits[0] < splits[1] < 1:
        raise ValueError("Splits must be two finite numbers strictly increasing between 0 and 1")

    row_count = len(X)
    if row_count == 0:
        raise ValueError("X must contain at least one row")
    order = np.argsort(X.index.to_numpy() if time_column == X.index.name else X[time_column].to_numpy())
    X = X.iloc[order]
    y = y.iloc[order]
    first_rows = max(1, int(row_count * splits[0]))
    sec_rows = max(first_rows + 1, int(row_count * splits[1]))
    sec_rows = min(sec_rows, row_count)
    time_values = pd.Series(X.index) if time_column == X.index.name else X[time_column]
    if np.any(~np.isfinite(time_values) | (time_values < 0)):
        raise ValueError("All time values must be finite and positive")
    first_time = time_values.iloc[first_rows - 1]
    sec_time = time_values.iloc[sec_rows - 1]
    train_mask = (time_values <= first_time).to_numpy()
    valid_mask = ((time_values > first_time) & (time_values <= sec_time)).to_numpy()
    test_mask = (time_values > sec_time).to_numpy()
    X_train, y_train = X.iloc[train_mask], y.iloc[train_mask]
    X_valid, y_valid = X.iloc[valid_mask], y.iloc[valid_mask]
    X_test, y_test = X.iloc[test_mask], y.iloc[test_mask]
    if X_train.empty or X_valid.empty or X_test.empty:
        raise ValueError("Times must be a able to form 3 partitions")
    return X_train, y_train, X_valid, y_valid, X_test, y_test



