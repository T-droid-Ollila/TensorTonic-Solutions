import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    
    """
    # Write code 
    x_array = np.array(x)
    x_shape = np.array(x).shape
    weights = np.random.randint(low=1e-2,high=1,size=x_shape)

    z = np.dot(weights,x_array)
    
    sigmoid_value = 1 / ( 1 + np.exp(-x_array))

    return sigmoid_value