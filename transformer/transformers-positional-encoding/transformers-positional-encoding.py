import torch
import math

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape (seq_length, d_model) and dtype float32 or float64.
    """
    # Positional sequence which corresponds to number of tokens which is denoted by sequence_length
    pos = torch.arange(0,seq_length).reshape(seq_length,1)
    # Simplified formula of exponent formula
    exp = torch.exp(torch.arange(0,d_model,2) * (-math.log(10000))/d_model)
    # Dense pos encoded matrix
    pos_matrix = torch.ones((seq_length,d_model),dtype=float)
    # Substitute the values depenidng on the evn and odd order sequnece
    pos_matrix[:,0::2] = torch.sin(exp*pos)
    pos_matrix[:,1::2] = torch.cos(exp*pos)

    return pos_matrix