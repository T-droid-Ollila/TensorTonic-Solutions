import math
import torch


def attend_with_cache(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      cache_k: torch.Tensor, cache_v: torch.Tensor) -> dict:
    """
    Returns the attention output for the new token and the caches with its key and value added.
    
    """
    # Analyze the shapes
    D = k.shape[-1]
    C = cache_k.shape[-1]

    # reshape to start as 1D
    newk = k[None,:]
    newv = v[None,:]
    # append
    K = torch.cat([cache_k,newk],dim=-2)
    V = torch.cat([cache_v,newv],dim=-2)
    # Create tensors with the same shape that will be append to
    matmul = q @ K.transpose(-2,-1) / math.sqrt(D)
    attention = torch.softmax(matmul,dim=-1) @ V
    return {'output':attention,
    'cache_k':K,
    'cache_v':V}
