import numpy as np

def normalize_3d(v: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as v.
    
    """
    # Write code here
    
    array_v = np.array(v,dtype=float)
    dot = np.sum(array_v**2,axis=-1,keepdims=True)
    sqrt = np.sqrt(dot)
                    
    value = np.divide(array_v, sqrt , out=np.zeros_like(array_v), where=sqrt != 0)
    return value