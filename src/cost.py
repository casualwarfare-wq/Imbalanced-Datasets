import pandas as pd
import numpy as np
def cost(amount:pd.Series):
    """
    Returns the cost threshold based on the amount
    Parameters: 
        amount: A number, pandas series or numpy array of amounts
    Returns:
        float: the cost given a single number or a mean of the costs if give an array or series
    """
    if isinstance(amount, pd.Series) or isinstance(amount, np.ndarray):
        return np.mean(5/(5+amount))
    return 5/(5+amount)


