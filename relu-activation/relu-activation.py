import numpy as np

def relu(x) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x
    
    """
    # Write code here
    x_array = np.array(x)
                      
    y = np.maximum(0,x_array)
    return y