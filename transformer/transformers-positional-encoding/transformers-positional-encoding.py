import torch

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape (seq_length, d_model) and dtype float32 or float64.
    
    """

    exp_term  = torch.exp((torch.arange(0,d_model,2)) *(-math.log(10000)/d_model))
    pos = torch.arange(0,seq_length).reshape(seq_length,1)
    matrix = torch.zeros((seq_length,d_model))
    matrix[:,0::2] = torch.sin(pos * exp_term)
    matrix[:,1::2] = torch.cos(pos * exp_term)
    
    return matrix