import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
def cost_threshold(amount: float | np.ndarray, fp_cost: float=5 ) -> float | np.ndarray:
    """
    Returns the cost threshold based on the amount for fraud
    Parameters: 
        amount: A number or numpy array of amounts for fraud
        fp_cost: the amount is costs for a false alarm (should be a fixed amount and default = 5)
    Returns:
        float or array: the cost threshold given a single number or a vector of the costs if given an array for fraud
    """
    if isinstance(amount, (float, int, np.integer, np.floating)) and not np.isfinite(amount) or amount <= 0:
            raise ValueError("There has to be a positive finite amount charged.")
    elif isinstance(amount, np.ndarray) and np.any(~np.isfinite(amount) | (amount <= 0)):
            raise ValueError("There needs to be a positive finite amount charged every time.")
    return fp_cost/(fp_cost+amount)


def total_cost(y_true, p_fraud, amount, threshold,fp_cost=5):
    y_true = np.asarray(y_true)
    p_fraud = np.asarray(p_fraud)
    amount = np.asarray(amount)
    threshold = np.asarray(threshold)  # may be a scalar or one value per transaction

    predict_fraud = p_fraud >= threshold
    false_positive = predict_fraud & (y_true == 0)
    missed_fraud = ~predict_fraud & (y_true == 1)

    return fp_cost * false_positive.sum() + amount[missed_fraud].sum()

def fraud_cost(y_true, y_pred, amount, fp_cost=5):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    amount = np.asarray(amount)
    false_positive = (y_true == 0) & (y_pred == 1)
    missed_fraud = (y_true == 1) & (y_pred == 0)
    return -(fp_cost * false_positive.sum() + amount[missed_fraud].sum())

