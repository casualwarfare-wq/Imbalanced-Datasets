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
    return {'no_resampling': Pipeline([('no_resampling', RandomForestClassifier(random_state=random_state, n_jobs=-1))]),
                                       'random_oversampling': Pipeline([('oversampler', RandomOverSampler()),('model', RandomForestClassifier(random_state=random_state,n_jobs=-1))]),
                                       'smote': Pipeline([('smote', SMOTE(random_state=random_state)), ('model', RandomForestClassifier(random_state=random_state, n_jobs=-1))])}
def thresholdtuner(model: BaseEstimator, random_state=42, response:str = 'predict_proba', scoring=None, thresholds=100):
    if scoring is None:
        sklearn.set_config(enable_metadata_routing=True)
        scoring = make_scorer(fraud_cost).set_score_request(amount=True, fp_cost=True)
    return TunedThresholdClassifierCV(model,scoring=scoring, response_method=response, random_state=random_state,cv='prefit',refit=False,thresholds=thresholds)

def calibrate(model: BaseEstimator, method:str = 'sigmoid'):
    return CalibratedClassifierCV(FrozenEstimator(model),method=method,n_jobs=-1)
def time_split(X: pd.DataFrame,y: pd.Series, splits: np.ndarray[float,float]):
    splits = np.asarray(splits)
    if splits.shape != (2,) or not np.issubdtype(splits.dtype, np.number) or not np.all(np.isfinite(splits)) or np.any((splits < 0) | (splits > 1)):
        raise ValueError("Splits must be two finite numbers between 0 and 1")
    splits = np.sort(splits)
    first_time = int(X.index.max()*splits[0])
    sec_time = int(X.index.max()*splits[1])
    X_train, y_train = X[X.index <= first_time], y[y.index <= first_time]
    X_valid, y_valid= X[(X.index>first_time) & (X.index <= sec_time)], y.loc[(y.index > first_time) & (y.index <= sec_time)]
    X_test, y_test = X[X.index > sec_time], y[y.index > sec_time]
    return (X_train, y_train), (X_valid, y_valid), (X_test, y_test)
if __name__ == "__main__":
    data = pd.read_csv('data/creditcard.csv', index_col=0)  
    print(data["Class"].dtype)



