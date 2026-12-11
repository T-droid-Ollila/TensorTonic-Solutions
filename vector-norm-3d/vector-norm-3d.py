import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    """
    Returns a float or a NumPy array.
    
    """
    # Write code here
    
    npv = np.array(v)
    sum = np.sum(npv**2,axis=-1)
    norm = np.sqrt(sum)

    return norm