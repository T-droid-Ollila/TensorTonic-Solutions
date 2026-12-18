from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    # Write code here
    median = np.median(x, axis=-1)
    mean = np.mean(x)
    # if x.shape > 1:
        # x = flatten(x)
    counted_val = Counter(x)
    mode = counted_val.most_common(1)[0][0]

    return {"median": median,
    "mode": mode,
    "mean":mean}