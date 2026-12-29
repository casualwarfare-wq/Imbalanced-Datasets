import numpy as np
from collections import namedtuple
def paired_summary(l1: list | np.ndarray, l2: list | np.ndarray, class_name:str, higher_better: bool = False) -> namedtuple:
    """
    Print a summary of the paired lists l1 and l2, including the mean, std, and the number of times l1 < l2.
    Parameters:
        l1 (list or array): The first list of values.
        l2 (list or array): The second list of values.
        class_name(str): The name of the namedtuple that is returned
        higher_better: Whether or not higher number means better in terms of scoring

    Returns:
        namedtuple(paired_mean, paired_std, (wins or losses), (wins or losses), ties): A namedtuple containing the mean, std of l1-l2, wins, 
        losses and ties. Each is it's own field. Postional Arguements may change depending on if higher_better is True or not. 
    """
    if len(l1) != len(l2):
        raise ValueError("Lists must be of the same length.")
    if len(l1) == 0 or len(l2) == 0:
        raise ValueError("Lists must not be empty.")
    if not isinstance(l1, np.ndarray):
        l1 = np.array(l1)
    if not isinstance(l2, np.ndarray):
        l2 = np.array(l2)
    diffs = l1 - l2
    if not higher_better:
        c = namedtuple(class_name, ['paired_mean', 'paired_std', 'wins', 'losses', 'ties'])
    else:
        c = namedtuple(class_name, ['paired_mean', 'paired_std', 'losses', 'wins', 'ties'])

    return c(np.mean(diffs), np.std(diffs, ddof=1), np.sum(diffs<0), np.sum(diffs>0), np.sum(diffs==0))

