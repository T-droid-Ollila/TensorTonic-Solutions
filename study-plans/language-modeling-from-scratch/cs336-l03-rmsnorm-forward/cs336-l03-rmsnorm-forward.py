import torch

def rmsnorm(x: torch.Tensor, g: torch.Tensor, epsilon: float) -> torch.Tensor:
    """
    Returns the RMS-normalized tensor with the same shape and dtype as x.
    """
    # implement 
    mean_s = torch.sum(x**2,axis=-1,keepdims=True) /x.shape[-1]
    rms = torch.sqrt( mean_s + epsilon)

    norm = (x / rms) * g

    return torch.Tensor(norm)
