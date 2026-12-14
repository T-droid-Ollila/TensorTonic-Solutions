import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the    shape of x.
    
    """
    # Write code here
    x = np.array(x)
    
    norm = np.linalg.norm(x)
    
    if (x.ndim == 1):
        max = np.max(x,0)
        new = x-max
        exp = np.exp(new)
        sum = np.sum(exp)
    else:
        max = np.max(x, axis=1 , keepdims=True)
        new = x-max
        exp = np.exp(new)
        sum = np.sum(exp,axis=1,keepdims=True)
        
    # Exponentiate the values
    return (exp/sum)
    