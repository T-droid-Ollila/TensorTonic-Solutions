import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    # i rep idx position of each dimension
    i = np.arange(0,d_model,2)
    embd_mat = np.zeros((seq_len,d_model))
    pos = np.arange(0,seq_len).reshape(seq_len,1)
    sin = np.sin((base**-(i /d_model))* pos)
    cos = np.cos((base**-(i /d_model))* pos)
    embd_mat[:,0::2] = sin
    embd_mat[:,1::2] = cos[:, :d_model//2]
    return embd_mat