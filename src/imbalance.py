import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.model_selection import TunedThresholdClassifierCV
from imblearn.pipeline import Pipeline
import cost
import sklearn
from sklearn.metrics import make_scorer
def models(random_state=42):
    return {'no_resampling': Pipeline([('no_resampling', RandomForestClassifier(random_state=random_state, n_jobs=-1))]),
                                       'random_oversampling': Pipeline([('oversampler', RandomOverSampler()),('model', RandomForestClassifier(random_state=random_state,n_jobs=-1))]),
                                       'smote': Pipeline([('smote', SMOTE(random_state=random_state)), ('model', RandomForestClassifier(random_state=random_state, n_jobs=-1))])}
def thresholdtuner(model, random_state=42, response:str = 'predict_proba', scoring=None, thresholds=100):
    if scoring is None:
        sklearn.set_config(enable_metadata_routing=True)
        scoring = make_scorer(cost.fraud_cost).set_score_request(amount=True, fp_cost=True)
    return TunedThresholdClassifierCV(model,scoring=scoring, response_method=response, random_state=random_state,cv='prefit',refit=False,thresholds=thresholds)

if __name__ == "__main__":
    data = pd.read_csv('data/creditcard.csv', index_col=0)  
    print(data["Class"].dtype)



