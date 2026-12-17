import math
import torch


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """
    Returns (output, weights) where each position attends only to itself and earlier positions."""
    T = q.shape[-2]
    scores = (q @ k.transpose(-2, -1)) / (math.sqrt(k.shape[-1]))
    mask = torch.tril(torch.ones((T,T),dtype=bool))
    masked_scores = scores.masked_fill(mask == 0, float('-inf'))

    softmax= torch.softmax(masked_scores,axis=-1) 
    softmax_scores = softmax @ v

    return (softmax_scores,softmax)
    # Assumptions
    # d rep d of the model and embeddings
    # Because the Q,K,V matrix are multiplied by embeddings , thus T rep number of embeddings
    # Since the point is to make later tokens not influenece earlier ones 
