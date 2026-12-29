import numpy as np
import pandas as pd
def cost_threshold(amount: float | np.ndarray, fp_cost: float=5, min_cost: float =50) -> float | np.ndarray:
    """
    Returns the cost threshold based on the amount for fraud

    Parameters: 
        amount: A number or numpy array of amounts for fraud
        fp_cost: the amount is costs for a false alarm (should be a fixed amount and default = 5)
        min_cost: the minimum cost for the amounts and sets amounts equal to this if less that the min.(Default =50)
    Returns:
        float or array: the cost threshold given a single number or a vector of the costs if given an array for fraud
    Policy:
        If amount/amounts is less than min_cost then it will cost min_cost for that amount.
    Raises:
        ValueError: If the min_cost is not a postive finite number.
        ValueError: If the amount is an array and any of the elements is not a positive finite amount
        ValueError: If the amount is a number but not finite or negative
        ValueError: If fp_cost is not a fixed positive finite number
    """
    if not isinstance(min_cost,(float, int, np.number)) or min_cost <= 0 or not np.isfinite(min_cost):
        raise ValueError('The minimum cost must be a postive finite number.')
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


def total_cost(y_true: np.ndarray | pd.Series, p_fraud: np.ndarray | pd.Series, amount: pd.Series | np.ndarray, threshold: np.ndarray | pd.Series | float,fp_cost: float=5, min_cost: float =50) -> float:
    """
    Calculate the total cost of false-positive predictions and missed fraud.

    Parameters:
        y_true: True binary labels, where 1 indicates fraud and 0 indicates
            a legitimate transaction.
        p_fraud: Predicted fraud probabilities for each transaction.
        amount: Transaction amounts; each amount below min_cost is charged
            at min_cost when fraud is missed.
        threshold: A scalar threshold or one threshold per transaction. A
            transaction is predicted as fraud when its probability meets or
            exceeds the threshold.
        fp_cost: Cost charged for each false-positive prediction.
        min_cost: Minimum amount charged for each missed-fraud transaction.
    Returns:
        float: Sum of false-positive costs and the amounts for missed fraud.
    Raises:
        ValueError: If input shapes cannot be broadcast.
        IndexError: If the missed-fraud mask cannot index the transaction
            amounts.
    """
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
    """
    Calculate the negative cost used to score binary fraud predictions.

    Parameters:
        y_true: True binary labels, where 1 indicates fraud and 0 indicates
            a legitimate transaction.
        y_pred: Predicted binary labels, where 1 indicates fraud.
        amount: Transaction amounts; each amount below min_cost is charged
            at min_cost when fraud is missed.
        fp_cost: Cost charged for each false-positive prediction.
        min_cost: Minimum amount charged for each missed-fraud transaction.
    Returns:
        float: Negative sum of false-positive costs and the amounts for
            missed fraud, so larger scores represent lower costs.
    Raises:
        ValueError: If input shapes cannot be broadcast.
        IndexError: If the missed-fraud mask cannot index the transaction
            amounts.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    amount = np.asarray(amount)
    false_positive = (y_true == 0) & (y_pred == 1)
    missed_fraud = (y_true == 1) & (y_pred == 0)
    amount = np.where(amount < min_cost, min_cost, amount) 
    return -(fp_cost * false_positive.sum() + amount[missed_fraud].sum())

