import numpy as np
import pandas as pd
import warnings
def cost_threshold(amount: float | np.ndarray, fp_cost: float=5, min_cost: float =50) -> float | np.ndarray:
    """
    Returns the cost threshold based on the amount for fraud

    Parameters: 
        amount: A number or numpy array of amounts for fraud
        fp_cost: the amount is costs for a false alarm (should be a fixed amount and default = 5)
        min_cost: the minimum cost for the amounts and sets amounts equal to this if less that the min.(Default =10)
    Returns:
        float or array: the cost threshold given a single number or a vector of the costs if given an array for fraud
    Policy:
        If amount is zero then it will cost 1 for amount.
    Warnings:
        ValueError: If the amount is an array and any of the elements is not a positive finite amount
        ValueError: If the amount is a number but not finite or negative
        ValueError: If fp_cost is not a fixed positive finite number
    """
    if isinstance(amount, (np.ndarray,pd.Series)):
        if np.any(~np.isfinite(amount) | (amount < 0)):
            raise ValueError("There needs to be a positive finite amount charged every time.")
        amount = np.where(amount < min_cost, min_cost, amount)
    elif isinstance(amount, (float, int, np.integer, np.floating)):
        if np.any(~np.isfinite(amount)| (amount < 0)):
            raise ValueError("There has to be a positive finite amount charged.")
        amount = min_cost if amount < min_cost else amount
    if not isinstance(fp_cost,(int,float,np.integer, np.floating)) or not np.isfinite(fp_cost) or fp_cost <=0:
        raise ValueError("False Postive Cost must be a finite positive number not an array.")
    
    return fp_cost/(fp_cost+amount)


def total_cost(y_true, p_fraud, amount: pd.Series | np.ndarray, threshold: np.ndarray | float,fp_cost: float=5, min_cost: float =50) -> float:
    y_true = np.asarray(y_true)
    p_fraud = np.asarray(p_fraud)
    amount = np.asarray(amount)
    amount = np.where(amount < min_cost, min_cost,amount)
    threshold = np.asarray(threshold)  # may be a scalar or one value per transaction

    predict_fraud = p_fraud >= threshold
    false_positive = predict_fraud & (y_true == 0)
    missed_fraud = ~predict_fraud & (y_true == 1)

    return fp_cost * false_positive.sum() + amount[missed_fraud].sum()

def fraud_cost(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray, amount: pd.Series | np.ndarray, fp_cost: float=5, min_cost: float=50) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    amount = np.asarray(amount)
    false_positive = (y_true == 0) & (y_pred == 1)
    missed_fraud = (y_true == 1) & (y_pred == 0)
    amount = np.where(amount < min_cost, min_cost, amount) 
    return -(fp_cost * false_positive.sum() + amount[missed_fraud].sum())

